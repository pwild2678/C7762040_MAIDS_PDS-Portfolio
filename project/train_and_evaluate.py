"""
MAIDS - Programming for Data Science (PDS)
Student ID: c7762040
Final Project: Dynamic Pricing Analysis & Fare Prediction for Rideshare Services (Uber & Lyft)

Script 1: Data Preprocessing, Exploratory Data Analysis (EDA), Model Training, and Serialisation.
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# Paths configured for running from inside project/ (or update data_path to "data/" if running from root)
data_path = "../data/"
output_path = "outputs/"

os.makedirs(output_path, exist_ok=True)
os.makedirs(data_path, exist_ok=True)


def load_and_clean_data(filepath: str, sample_size: int = 50000) -> pd.DataFrame:
    """
    Loads the rideshare dataset, parses mixed datetime formats, coerces corrupted
    numeric strings, handles missing values, filters outliers, and prepares features.
    """
    print("--- 1. LOADING & PREPROCESSING DATA ---")
    df = pd.read_csv(filepath)
    print(f"Initial dataset shape: {df.shape}")

    # Standardise datetime using format='mixed' (prevents NaT loss on mixed date strings)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], format="mixed", errors="coerce")
        # Fallback to timestamp column if any datetime rows still failed
        if df["datetime"].isna().any() and "timestamp" in df.columns:
            ts_numeric = pd.to_numeric(df["timestamp"], errors="coerce")
            unit = "ms" if ts_numeric.max() > 1e11 else "s"
            df["datetime"] = df["datetime"].fillna(pd.to_datetime(ts_numeric, unit=unit, errors="coerce"))
        df["hour"] = df["datetime"].dt.hour
    elif "timestamp" in df.columns:
        ts_numeric = pd.to_numeric(df["timestamp"], errors="coerce")
        unit = "ms" if ts_numeric.max() > 1e11 else "s"
        df["datetime"] = pd.to_datetime(ts_numeric, unit=unit, errors="coerce")
        df["hour"] = df["datetime"].dt.hour

    # Select core relevant features
    candidate_cols = [
        "cab_type", "name", "distance", "surge_multiplier",
        "temperature", "short_summary", "humidity", "windSpeed",
        "hour", "price"
    ]
    available_cols = [col for col in candidate_cols if col in df.columns]
    df = df[available_cols].copy()

    # Coerce numeric columns to float (converts corrupted strings like 'NA' or '$' into NaN)
    expected_numeric = ["distance", "surge_multiplier", "temperature", "humidity", "windSpeed", "hour", "price"]
    for col in expected_numeric:
        if col in df.columns:
            # Strip any accidental '$' symbols before converting
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.replace("$", "", regex=False).str.strip()
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print("\nMissing/corrupted values detected after type coercion:\n", df.isna().sum())

    # Drop rows where target 'price' is missing or corrupted
    df.dropna(subset=["price"], inplace=True)

    # Impute remaining numeric nulls with median (robust to skewed distributions)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col].fillna(df[col].median(), inplace=True)

    # Impute categorical nulls with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # Remove duplicate records and invalid non-positive prices or distances
    df.drop_duplicates(inplace=True)
    df = df[(df["price"] > 0) & (df["distance"] > 0)]

    # Filter extreme price outliers using the Interquartile Range (IQR) method
    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    df = df[df["price"] <= upper_bound]

    print(f"\nCleaned dataset shape: {df.shape}")

    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        print(f"Sampled {sample_size} records for efficient training.")

    return df


def perform_eda_and_mct(df: pd.DataFrame) -> None:
    """
    Computes Measures of Central Tendency (Mean, Median, Mode), Dispersion, and Skewness,
    and saves EDA visualisations to project/outputs/ for the coursework report.
    """
    print("\n--- 2. EXPLORATORY DATA ANALYSIS & CENTRAL TENDENCY ---")
    numeric_cols = ["price", "distance", "surge_multiplier", "temperature", "humidity", "windSpeed"]
    numeric_cols = [c for c in numeric_cols if c in df.columns]

    summary_stats = pd.DataFrame({
        "Mean": df[numeric_cols].mean(),
        "Median": df[numeric_cols].median(),
        "Mode": df[numeric_cols].mode().iloc[0],
        "Std_Dev": df[numeric_cols].std(),
        "Skewness": df[numeric_cols].skew()
    })
    print("\nStatistical Summary (MCT & Skewness):")
    print(summary_stats.round(3))

    # Chart 1: Price Distribution by Cab Type (Uber vs Lyft)
    if "cab_type" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df, x="cab_type", y="price", palette="Set2")
        plt.title("Fare Price Distribution: Uber vs. Lyft")
        plt.xlabel("Rideshare Provider")
        plt.ylabel("Price ($)")
        plt.tight_layout()
        plt.savefig(output_path + "eda_price_by_provider.png", dpi=300)
        plt.close()

    # Chart 2: Average Price by Service Tier
    if "name" in df.columns:
        plt.figure(figsize=(10, 5))
        order = df.groupby("name")["price"].mean().sort_values(ascending=False).index
        sns.barplot(data=df, x="price", y="name", order=order, palette="viridis")
        plt.title("Average Fare Price by Service Tier")
        plt.xlabel("Average Price ($)")
        plt.ylabel("Service Type")
        plt.tight_layout()
        plt.savefig(output_path + "eda_price_by_service.png", dpi=300)
        plt.close()

    # Chart 3: Correlation Heatmap
    plt.figure(figsize=(8, 6))
    corr_matrix = df.corr(numeric_only=True)
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_path + "eda_correlation_heatmap.png", dpi=300)
    plt.close()

    print(f"EDA charts saved to {output_path}.")


def train_and_evaluate_models(df: pd.DataFrame) -> None:
    """
    Encodes categorical features, compares Linear Regression vs. Random Forest Regressor,
    plots feature importances, and serialises the best model using Pickle.
    """
    print("\n--- 3. MODEL BUILDING & EVALUATION ---")
    df_encoded = df.copy()
    encoders = {}

    categorical_cols = df_encoded.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        encoders[col] = le

    X = df_encoded.drop(columns=["price"])
    y = df_encoded["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Baseline Model: Multiple Linear Regression (Week 8)
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)

    lr_r2 = r2_score(y_test, lr_preds)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
    lr_mae = mean_absolute_error(y_test, lr_preds)

    # Primary Model: Random Forest Regressor (Week 9)
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)

    rf_r2 = r2_score(y_test, rf_preds)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_mae = mean_absolute_error(y_test, rf_preds)

    print(f"\nLinear Regression  -> R²: {lr_r2:.4f} | RMSE: ${lr_rmse:.2f} | MAE: ${lr_mae:.2f}")
    print(f"Random Forest      -> R²: {rf_r2:.4f} | RMSE: ${rf_rmse:.2f} | MAE: ${rf_mae:.2f}")

    # Chart 4: Feature Importance Plot
    importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)
    plt.figure(figsize=(8, 5))
    importances.plot(kind="barh", color="teal")
    plt.title("Random Forest Feature Importance on Rideshare Price")
    plt.xlabel("Relative Importance Score")
    plt.tight_layout()
    plt.savefig(output_path + "model_feature_importance.png", dpi=300)
    plt.close()

    # Chart 5: Actual vs. Predicted Scatter Plot
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test[:500], rf_preds[:500], alpha=0.5, color="royalblue")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
    plt.title("Actual vs. Predicted Fare Price (Sample of 500 Test Rides)")
    plt.xlabel("Actual Price ($)")
    plt.ylabel("Predicted Price ($)")
    plt.tight_layout()
    plt.savefig(output_path + "model_actual_vs_predicted.png", dpi=300)
    plt.close()

    # Save model bundle using Pickle
    model_bundle = {
        "model": rf_model,
        "encoders": encoders,
        "feature_columns": list(X.columns),
        "metrics": {"r2": rf_r2, "rmse": rf_rmse, "mae": rf_mae}
    }
    model_file = data_path + "rideshare_rf_model.sav"
    with open(model_file, "wb") as f:
        pickle.dump(model_bundle, f)

    print(f"\nModel bundle successfully pickled to: {model_file}")


if __name__ == "__main__":
    DATASET_FILE = data_path + "TaxiRideShare .csv"
    cleaned_df = load_and_clean_data(DATASET_FILE)
    perform_eda_and_mct(cleaned_df)
    train_and_evaluate_models(cleaned_df)
