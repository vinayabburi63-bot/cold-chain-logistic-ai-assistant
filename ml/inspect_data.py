
import pandas as pd

# Load the original dataset
file_path = "data/raw/dynamic_supply_chain_logistics_dataset.csv"

df = pd.read_csv(file_path)

print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)

print("\nDuplicate records:", df.duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum())

# Convert timestamp into datetime
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

print("\nInvalid timestamps:", df["timestamp"].isna().sum())

print("\n========== RISK DISTRIBUTION ==========")

print(df["risk_classification"].value_counts())

print("\nRisk percentages:")
print(
    df["risk_classification"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# Compare numerical features across risk categories
print("\n========== FEATURE COMPARISON BY RISK ==========")

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

risk_comparison = df.groupby(
    "risk_classification"
)[numeric_columns].mean().round(3)

print(risk_comparison.T.to_string())

# Examine correlations among numerical variables
print("\n========== NUMERICAL CORRELATIONS ==========")

correlation = df[numeric_columns].corr()

print(
    correlation.round(2).to_string()
)

print("\n========== DATA INSPECTION COMPLETE ==========")
