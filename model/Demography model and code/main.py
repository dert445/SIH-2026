import pandas as pd

# Load dataset
df = pd.read_csv("data/koa_synthetic_dataset.csv")

# Basic information
print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# Severity distribution
print("\nSeverity Distribution:")
print(df["severity_label"].value_counts())

print("\nSeverity Distribution (%):")
print(df["severity_label"].value_counts(normalize=True) * 100)

# Unique values in categorical columns
categorical_columns = [
    "sex",
    "bmi_category",
    "occupation",
    "topology",
    "state",
    "district",
    "squat_toilet",
    "diet_adequate",
    "hypertension",
    "diabetes"
]

print("\nUnique Values:")
for column in categorical_columns:
    print(f"\n{column}:")
    print("Number of unique values:", df[column].nunique())
    print(df[column].unique()[:20])