import pandas as pd

from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/koa_synthetic_dataset.csv")


print("=== CORRELATION WITH LINEAR PREDICTOR ===")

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

correlations = (
    df[numerical_columns + ["linear_predictor_eta"]]
    .corr()["linear_predictor_eta"]
    .sort_values(ascending=False)
)

print(correlations.round(4))


print("\n=== MEAN ETA BY BMI CATEGORY ===")

print(
    df.groupby("bmi_category")["linear_predictor_eta"]
    .agg(["mean", "std", "count"])
    .round(4)
)


print("\n=== MEAN ETA BY OCCUPATION ===")

print(
    df.groupby("occupation")["linear_predictor_eta"]
    .agg(["mean", "std", "count"])
    .sort_values("mean", ascending=False)
    .round(4)
)


print("\n=== MEAN ETA BY TOPOLOGY ===")

print(
    df.groupby("topology")["linear_predictor_eta"]
    .agg(["mean", "std", "count"])
    .sort_values("mean", ascending=False)
    .round(4)
)


print("\n=== MEAN ETA BY STATE ===")

print(
    df.groupby("state")["linear_predictor_eta"]
    .agg(["mean", "std", "count"])
    .sort_values("mean", ascending=False)
    .round(4)
)


print("\n=== MEAN ETA BY MEDICAL CONDITION ===")

for column in ["hypertension", "diabetes", "squat_toilet", "diet_adequate", "sex"]:
    print(f"\n{column}:")
    print(
        df.groupby(column)["linear_predictor_eta"]
        .mean()
        .round(4)
    )