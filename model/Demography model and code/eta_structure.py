import pandas as pd
import numpy as np


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("data/koa_synthetic_dataset.csv")


# ============================================================
# NUMERICAL FEATURES
# ============================================================

numerical_features = [
    "age",
    "bmi",
    "occupation_risk_level",
    "latitude",
    "longitude",
    "elevation_m",
    "squat_toilet",
    "diet_adequate",
    "hypertension",
    "diabetes",
    "linear_predictor_eta"
]


# ============================================================
# CORRELATION
# ============================================================

corr = df[numerical_features].corr()

print("\n========================================")
print("       CORRELATION WITH ETA")
print("========================================")

eta_corr = (
    corr["linear_predictor_eta"]
    .drop("linear_predictor_eta")
    .sort_values(
        key=lambda x: abs(x),
        ascending=False
    )
)

print(eta_corr)


# ============================================================
# ETA RANGE
# ============================================================

print("\n========================================")
print("             ETA RANGE")
print("========================================")

print(
    "Minimum η:",
    df["linear_predictor_eta"].min()
)

print(
    "Maximum η:",
    df["linear_predictor_eta"].max()
)

print(
    "Mean η:",
    df["linear_predictor_eta"].mean()
)

print(
    "Std η:",
    df["linear_predictor_eta"].std()
)


# ============================================================
# UNIQUE VALUES OF CATEGORICAL VARIABLES
# ============================================================

categorical_features = [
    "sex",
    "occupation",
    "topology"
]

print("\n========================================")
print("       CATEGORICAL VARIABLES")
print("========================================")

for feature in categorical_features:

    print(f"\n{feature}:")

    print(
        df[feature]
        .value_counts()
    )


# ============================================================
# GROUP ETA MEANS
# ============================================================

for feature in categorical_features:

    print("\n========================================")
    print(f"ETA BY {feature.upper()}")
    print("========================================")

    print(
        df.groupby(feature)["linear_predictor_eta"]
        .agg(["mean", "std", "min", "max"])
        .sort_values("mean")
    )