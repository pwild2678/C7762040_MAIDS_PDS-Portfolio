'''
MAIDS - Programming for Data Science (PDS)
Student ID: c7762040
Final Project: Gradio GUI for Uber & Lyft Fare Prediction
'''

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import pickle
import gradio as gr

# Load the saved Random Forest model (Week 9)
data_path = "../data/"
filename = data_path + "rideshare_rf_model.sav"
loaded_data = pickle.load(open(filename, 'rb'))

model = loaded_data['model']
model_columns = loaded_data['columns']

# Separate service tiers by provider
UBER_TIERS = ['UberX', 'UberXL', 'Black', 'Black SUV', 'WAV', 'UberPool']
LYFT_TIERS = ['Lyft', 'Lyft XL', 'Lux', 'Lux Black', 'Lux Black XL', 'Shared']

# Helper function to update the service tier dropdown when cab_type changes
def update_service_tiers(cab_type):
    if cab_type == 'Uber':
        return gr.Dropdown(choices=UBER_TIERS, value='UberX')
    else:
        return gr.Dropdown(choices=LYFT_TIERS, value='Lyft')

# Function 1: Single Ride Prediction
def predict_fare(cab_type, service_name, distance, surge_multiplier, temperature, humidity, windSpeed, hour):
    input_df = pd.DataFrame([{
        'cab_type': cab_type,
        'name': service_name,
        'distance': distance,
        'surge_multiplier': surge_multiplier,
        'temperature': temperature,
        'humidity': humidity,
        'windSpeed': windSpeed,
        'hour': hour
    }])

    # Apply get_dummies encoding and align columns with training data
    input_encoded = pd.get_dummies(input_df, columns=['cab_type', 'name'])
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_encoded)
    return f"Predicted Fare: ${round(prediction[0], 2)}"

# Function 2: Batch CSV Prediction
def predict_batch(file):
    df = pd.read_csv(file.name)
    if 'datetime' in df.columns and 'hour' not in df.columns:
        df['hour'] = pd.to_datetime(df['datetime'], format='mixed', errors='coerce').dt.hour.fillna(12)

    numeric_cols = ['distance', 'surge_multiplier', 'temperature', 'humidity', 'windSpeed', 'hour']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    df_encoded = pd.get_dummies(df, columns=['cab_type', 'name'])
    df_encoded = df_encoded.reindex(columns=model_columns, fill_value=0)

    df['Predicted_Price'] = model.predict(df_encoded).round(2)
    output_file = "outputs/batch_predictions.csv"
    df.to_csv(output_file, index=False)
    return df[['cab_type', 'name', 'distance', 'surge_multiplier', 'Predicted_Price']].head(10)

# Build Gradio Interface
with gr.Blocks(title="Uber & Lyft Fare Predictor") as app:
    gr.Markdown("# Uber & Lyft Rideshare Fare Predictor")

    with gr.Tab("Single Ride Prediction"):
        cab_input = gr.Dropdown(['Uber', 'Lyft'], value='Uber', label="Cab Type")
        service_input = gr.Dropdown(UBER_TIERS, value='UberX', label="Service Tier")
        distance_input = gr.Number(value=2.5, label="Distance (miles)")
        surge_input = gr.Number(value=1.0, label="Surge Multiplier (e.g. 1.0, 1.25, 1.5)")
        temp_input = gr.Number(value=40.0, label="Temperature (F)")
        humidity_input = gr.Number(value=0.70, label="Humidity (0 to 1)")
        wind_input = gr.Number(value=6.0, label="Wind Speed (mph)")
        hour_input = gr.Number(value=17, label="Hour of Day (0-23)")

        predict_btn = gr.Button("Predict Fare", variant="primary")
        single_output = gr.Textbox(label="Result")

        # Update service tier options automatically when Cab Type changes
        cab_input.change(fn=update_service_tiers, inputs=cab_input, outputs=service_input)

        predict_btn.click(
            fn=predict_fare,
            inputs=[cab_input, service_input, distance_input, surge_input, temp_input, humidity_input, wind_input, hour_input],
            outputs=single_output
        )

    with gr.Tab("Batch CSV Prediction"):
        file_input = gr.File(label="Upload CSV File")
        batch_btn = gr.Button("Run Batch Prediction", variant="primary")
        batch_output = gr.Dataframe(label="Batch Predictions (First 10 Rows)")

        batch_btn.click(fn=predict_batch, inputs=file_input, outputs=batch_output)

app.launch(show_api=False, inbrowser=True)