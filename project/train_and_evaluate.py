'''
MAIDS - Programming for Data Science (PDS)
Student ID: c7762040
Final Project: Uber & Lyft Rideshare Dynamic Pricing Analysis & Prediction
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load Dataset (Week 6 & 7)
data_path = "../data/"
df = pd.read_csv(data_path + "TaxiRideShare .csv")
print("Initial Shape:", df.shape)

# Convert datetime and extract hour (Week 7)
df['datetime'] = pd.to_datetime(df['datetime'], format='mixed', errors='coerce')
df['hour'] = df['datetime'].dt.hour

# Select relevant columns for analysis (Week 3)
cols = ['cab_type', 'name', 'distance', 'surge_multiplier', 'temperature', 'humidity', 'windSpeed', 'hour', 'price']
df = df[cols]

# Convert numeric columns cleanly and check missing values (Week 7)
numeric_cols = ['distance', 'surge_multiplier', 'temperature', 'humidity', 'windSpeed', 'hour', 'price']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print("\nMissing values before cleaning:")
print(df.isna().sum())

# Drop rows where price is missing, fill other missing values with median/mode (Week 7)
df.dropna(subset=['price'], inplace=True)
df['hour'].fillna(df['hour'].median(), inplace=True)
df['temperature'].fillna(df['temperature'].median(), inplace=True)
df['windSpeed'].fillna(df['windSpeed'].median(), inplace=True)
df['name'].fillna(df['name'].mode()[0], inplace=True)

# Remove duplicates and unrealistic outliers (Week 7)
df.drop_duplicates(inplace=True)
df = df[(df['price'] > 0) & (df['price'] < 60)]
df = df[df['distance'] > 0]

print("\nCleaned Shape:", df.shape)

# 2. Exploratory Data Analysis & Central Tendency (Week 3 & Week 4)
print("\n--- Statistical Summary ---")
print("Mean:\n", df[numeric_cols].mean())
print("\nMedian:\n", df[numeric_cols].median())
print("\nMode:\n", df[numeric_cols].mode().iloc[0])
print("\nSkewness:\n", df[numeric_cols].skew())

print("\nAverage Price by Provider:")
print(df.groupby('cab_type')['price'].mean())

print("\nAverage Price by Service Tier:")
print(df.groupby('name')['price'].mean().sort_values(ascending=False))

# Chart 1: Boxplot of Price by Cab Type (Uber vs Lyft)
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='cab_type', y='price')
plt.title('Fare Price Distribution: Uber vs Lyft')
plt.xlabel('Provider')
plt.ylabel('Price ($)')
plt.savefig('outputs/eda_price_by_provider.png')
plt.show()

# Chart 2: Bar Chart of Average Price by Service Tier
plt.figure(figsize=(10, 5))
avg_service = df.groupby('name')['price'].mean().sort_values(ascending=False)
sns.barplot(x=avg_service.values, y=avg_service.index)
plt.title('Average Fare Price by Service Tier')
plt.xlabel('Average Price ($)')
plt.ylabel('Service Tier')
plt.tight_layout()
plt.savefig('outputs/eda_price_by_service.png')
plt.show()

# Chart 3: Correlation Heatmap (Week 4)
plt.figure(figsize=(8, 6))
correlation_matrix = df.corr(numeric_only=True)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('outputs/eda_correlation_heatmap.png')
plt.show()

# 3. Model Building & Evaluation (Week 8 & Week 9)
# Convert text columns (cab_type, name) into numeric dummy columns
df_model = pd.get_dummies(df, columns=['cab_type', 'name'], drop_first=True)

X = df_model.drop(['price'], axis=1)
y = df_model['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model 1: Linear Regression (Week 8)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

print("\n--- Linear Regression Results ---")
print("MSE:", round(mean_squared_error(y_test, lr_preds), 2))
print("R2 Score:", round(r2_score(y_test, lr_preds), 4))

# Model 2: Random Forest Regressor (Week 9)
rf_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

print("\n--- Random Forest Results ---")
print("MSE:", round(mean_squared_error(y_test, rf_preds), 2))
print("R2 Score:", round(r2_score(y_test, rf_preds), 4))

# Chart 4: Feature Importance (Shows what factors influence price most)
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(8, 6))
importances.tail(10).plot(kind='barh', color='teal')
plt.title('Top 10 Factors Influencing Rideshare Price')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('outputs/model_feature_importance.png')
plt.show()

# Chart 5: Actual vs Predicted Prices (Week 8)
plt.figure(figsize=(7, 5))
plt.scatter(y_test[:300], rf_preds[:300], color='blue', alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
plt.title('Actual vs Predicted Fare Prices (Random Forest)')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.tight_layout()
plt.savefig('outputs/model_actual_vs_predicted.png')
plt.show()

# 4. Save Model Using Pickle (Week 9)
model_data = {
    'model': rf_model,
    'columns': list(X.columns)
}
filename = data_path + 'rideshare_rf_model.sav'
pickle.dump(model_data, open(filename, 'wb'))
print("\nModel saved successfully to:", filename)