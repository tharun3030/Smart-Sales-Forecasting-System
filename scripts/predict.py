import pandas as pd
import joblib

# Load files
test = pd.read_csv("data/raw/test.csv")
features = pd.read_csv("data/raw/features.csv")
stores = pd.read_csv("data/raw/stores.csv")

print("Loading datasets...")

# Merge features
df = pd.merge(
    test,
    features,
    on=["Store", "Date", "IsHoliday"],
    how="left"
)

df = pd.merge(
    df,
    stores,
    on="Store",
    how="left"
)

print("Merged Shape:", df.shape)

# Fill missing markdown values
markdown_cols = [
    "MarkDown1",
    "MarkDown2",
    "MarkDown3",
    "MarkDown4",
    "MarkDown5"
]

for col in markdown_cols:
    df[col] = df[col].fillna(0)

df["CPI"] = df["CPI"].fillna(df["CPI"].median())
df["Unemployment"] = df["Unemployment"].fillna(
    df["Unemployment"].median()
)

# Date features
df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
df["Quarter"] = df["Date"].dt.quarter
df["DayOfYear"] = df["Date"].dt.dayofyear

# Encode columns
df["Type"] = df["Type"].astype("category").cat.codes
df["IsHoliday"] = df["IsHoliday"].astype(int)

# Placeholder values for lag features
# In a real production system these would come
# from historical sales records.

df["Lag_1"] = 20000
df["Lag_4"] = 18000
df["Lag_12"] = 15000

df["Rolling_4"] = 19000
df["Rolling_12"] = 17000

df["Store_Avg_Sales"] = 20000
df["Dept_Avg_Sales"] = 18000

# Remove Date
df = df.drop(columns=["Date"])

# Match training feature order
features_used = [
    'Store',
    'Dept',
    'IsHoliday',
    'Temperature',
    'Fuel_Price',
    'MarkDown1',
    'MarkDown2',
    'MarkDown3',
    'MarkDown4',
    'MarkDown5',
    'CPI',
    'Unemployment',
    'Type',
    'Size',
    'Year',
    'Month',
    'Week',
    'Quarter',
    'DayOfYear',
    'Lag_1',
    'Lag_4',
    'Lag_12',
    'Rolling_4',
    'Rolling_12',
    'Store_Avg_Sales',
    'Dept_Avg_Sales'
]

X = df[features_used]

# Load model
model = joblib.load(
    "models/best_model.pkl"
)

print("Generating predictions...")

predictions = model.predict(X)

output = test.copy()
output["Predicted_Weekly_Sales"] = predictions

output.to_csv(
    "data/processed/predictions.csv",
    index=False
)

print(
    "Predictions saved to data/processed/predictions.csv"
)

print(output.head())