"""
MAIDS - Programming for Data Science (PDS)
Student ID: c7762040
Final Project: Gradio Web GUI for Single & Batch Rideshare Fare Prediction.
"""

import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr

data_path = "../data/"
output_path = "outputs/"
os.makedirs(output_path, exist_ok=True)

MODEL_FILE = data_path + "rideshare_rf_model.sav"

# Load trained model bundle
with open(MODEL_FILE, "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
encoders = bundle["encoders"]
feature_columns = bundle["feature_columns"]


def encode_input_df(input_df: pd.DataFrame) -> pd.DataFrame:
    """Applies type coercion and saved LabelEncoders safely to incoming single or batch data."""
    df_proc = input_df.copy()

    # Extract hour if batch CSV includes datetime/timestamp instead of an hour column
    if "hour" not in df_proc.columns:
        if "datetime" in df_proc.columns:
            df_proc["datetime"] = pd.to_datetime(df_proc["datetime"], format="mixed", errors="coerce")
            df_proc["hour"] = df_proc["datetime"].dt.hour.fillna(12)
        elif "timestamp" in df_proc.columns:
            ts_num = pd.to_numeric(df_proc["timestamp"], errors="coerce")
            unit = "ms" if ts_num.max() > 1e11 else "s"
            df_proc["hour"] = pd.to_datetime(ts_num, unit=unit, errors="coerce").dt.hour.fillna(12)

    # Coerce numeric columns cleanly (handles dirty strings in raw batch CSVs)
    numeric_features = ["distance", "surge_multiplier", "temperature", "humidity", "windSpeed", "hour"]
    for col in numeric_features:
        if col in df_proc.columns:
            if df_proc[col].dtype == object:
                df_proc[col] = df_proc[col].astype(str).str.replace("$", "", regex=False).str.strip()
            df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce").fillna(0)

    for col, le in encoders.items():
        if col in df_proc.columns:
            known_classes = set(le.classes_)
            df_proc[col] = df_proc[col].astype(str).apply(
                lambda x: x if x in known_classes else le.classes_[0]
            )
            df_proc[col] = le.transform(df_proc[col])

    # Ensure exact column order expected by the trained model
    for col in feature_columns:
        if col not in df_proc.columns:
            df_proc[col] = 0
    return df_proc[feature_columns]


def predict_single_ride(
    cab_type: str,
    service_name: str,
    distance: float,
    surge_multiplier: float,
    temperature: float,
    short_summary: str,
    humidity: float,
    wind_speed: float,
    hour: int
) -> str:
    """Predicts the fare for a single ride request."""
    row = pd.DataFrame([{
        "cab_type": cab_type,
        "name": service_name,
        "distance": distance,
        "surge_multiplier": surge_multiplier,
        "temperature": temperature,
        "short_summary": short_summary,
        "humidity": humidity,
        "windSpeed": wind_speed,
        "hour": hour
    }])

    X_input = encode_input_df(row)
    prediction = model.predict(X_input)[0]
    return f"Estimated Fare: ${prediction:.2f}"


def predict_batch_csv(csv_file) -> tuple:
    """Predicts fares for multiple records uploaded via CSV and generates a summary chart."""
    if csv_file is None:
        return None, None

    df_batch = pd.read_csv(csv_file.name)
    X_batch = encode_input_df(df_batch)
    df_batch["Predicted_Price ($)"] = model.predict(X_batch).round(2)

    output_csv = output_path + "batch_predictions.csv"
    df_batch.to_csv(output_csv, index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    df_batch["Predicted_Price ($)"].hist(bins=20, color="teal", edgecolor="black", ax=ax)
    ax.set_title("Distribution of Predicted Batch Fares")
    ax.set_xlabel("Predicted Price ($)")
    ax.set_ylabel("Number of Rides")
    plt.tight_layout()

    return df_batch[["cab_type", "name", "distance", "surge_multiplier", "Predicted_Price ($)"]].head(15), fig


cab_choices = list(encoders["cab_type"].classes_) if "cab_type" in encoders else ["Uber", "Lyft"]
service_choices = list(encoders["name"].classes_) if "name" in encoders else ["UberX", "UberXL", "Black", "Lyft", "Lyft XL"]
weather_choices = list(encoders["short_summary"].classes_) if "short_summary" in encoders else ["Clear", "Overcast", "Light Rain"]

with gr.Blocks(title="Rideshare Dynamic Fare Predictor") as demo:
    gr.Markdown("# Rideshare Dynamic Pricing & Fare Predictor (Uber & Lyft)")
    gr.Markdown("Predict single ride fares interactively or upload a CSV file for batch fare estimation.")

    with gr.Tab("Single Ride Prediction"):
        with gr.Row():
            cab_in = gr.Dropdown(choices=cab_choices, value=cab_choices[0], label="Provider (Cab Type)")
            service_in = gr.Dropdown(choices=service_choices, value=service_choices[0], label="Service Tier")
            weather_in = gr.Dropdown(choices=weather_choices, value=weather_choices[0], label="Weather Summary")

        with gr.Row():
            dist_in = gr.Slider(0.1, 10.0, value=2.5, step=0.1, label="Distance (miles)")
            surge_in = gr.Slider(1.0, 3.0, value=1.0, step=0.25, label="Surge Multiplier")
            hour_in = gr.Slider(0, 23, value=17, step=1, label="Hour of Day (0-23)")

        with gr.Row():
            temp_in = gr.Number(value=40.0, label="Temperature (°F)")
            hum_in = gr.Slider(0.0, 1.0, value=0.70, step=0.05, label="Humidity (0-1)")
            wind_in = gr.Number(value=6.0, label="Wind Speed (mph)")

        predict_btn = gr.Button("Predict Fare", variant="primary")
        single_out = gr.Textbox(label="Prediction Result")

        predict_btn.click(
            fn=predict_single_ride,
            inputs=[cab_in, service_in, dist_in, surge_in, temp_in, weather_in, hum_in, wind_in, hour_in],
            outputs=single_out
        )

    with gr.Tab("Batch CSV Prediction"):
        gr.Markdown("Upload a CSV containing ride features (you can test directly with `TaxiRideShare .csv`).")
        file_in = gr.File(label="Upload Ride Data CSV", file_types=[".csv"])
        batch_btn = gr.Button("Run Batch Predictions", variant="primary")
        batch_table = gr.Dataframe(label="Sample Predictions (First 15 Rows)")
        batch_plot = gr.Plot(label="Predicted Fare Distribution")

        batch_btn.click(
            fn=predict_batch_csv,
            inputs=file_in,
            outputs=[batch_table, batch_plot]
        )

if __name__ == "__main__":
    demo.launch()
