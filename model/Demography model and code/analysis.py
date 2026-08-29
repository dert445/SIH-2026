import pandas as pd

# Load dataset
df = pd.read_csv("data/koa_synthetic_dataset.csv")

print("=== NUMERICAL FEATURES ===")

numerical_columns = [
    "age",
    "height_m",
    "weight_kg",
    "bmi",
    "occupation_risk_level",
    "latitude",
    "longitude",
    "elevation_m",
    "squat_toilet",
    "diet_adequate",
    "hypertension",
    "diabetes"
]

print(df[numerical_columns].describe().T)


print("\n=== AVERAGE VALUES BY OA SEVERITY ===")

print(
    df.groupby("severity_label")[numerical_columns]
    .mean()
    .round(2)
)


print("\n=== CATEGORICAL DISTRIBUTIONS ===")

categorical_columns = [
    "bmi_category",
    "occupation",
    "topology",
    "state"
]

for column in categorical_columns:
    print(f"\n--- {column} ---")
    print(
        pd.crosstab(
            df[column],
            df["severity_label"],
            normalize="index"
        ).round(3)
    )