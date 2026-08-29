import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("data/koa_synthetic_dataset.csv")


# ============================================================
# 2. FEATURES
# ============================================================

features = [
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
    "sex",
    "bmi_category",
    "occupation",
    "topology",
    "state",
    "district"
]

X = df[features]
y = df["linear_predictor_eta"]


categorical_features = [
    "sex",
    "bmi_category",
    "occupation",
    "topology",
    "state",
    "district"
]


# ============================================================
# 3. PREPROCESSOR
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ============================================================
# 4. MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)


pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ============================================================
# 5. TRAIN / TEST
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("Training model...")

pipeline.fit(X_train, y_train)

print("Model trained.")


# ============================================================
# 6. PREDICT ETA
# ============================================================

eta_pred = pipeline.predict(X_test)

eta_actual = y_test.values


# ============================================================
# 7. TRUE PROBABILITIES
# ============================================================

true_early = 1 / (1 + np.exp(eta_actual - 2.5))

true_severe = 1 / (1 + np.exp(4 - eta_actual))

true_moderate = (
    1
    - true_early
    - true_severe
)


# ============================================================
# 8. PREDICTED PROBABILITIES
# ============================================================

pred_early = 1 / (1 + np.exp(eta_pred - 2.5))

pred_severe = 1 / (1 + np.exp(4 - eta_pred))

pred_moderate = (
    1
    - pred_early
    - pred_severe
)


# ============================================================
# 9. ETA METRICS
# ============================================================

eta_mae = mean_absolute_error(
    eta_actual,
    eta_pred
)

eta_r2 = r2_score(
    eta_actual,
    eta_pred
)


# ============================================================
# 10. PROBABILITY ERRORS
# ============================================================

early_mae = mean_absolute_error(
    true_early,
    pred_early
)

moderate_mae = mean_absolute_error(
    true_moderate,
    pred_moderate
)

severe_mae = mean_absolute_error(
    true_severe,
    pred_severe
)


# ============================================================
# 11. MAXIMUM ERRORS
# ============================================================

early_max = np.max(
    np.abs(true_early - pred_early)
)

moderate_max = np.max(
    np.abs(true_moderate - pred_moderate)
)

severe_max = np.max(
    np.abs(true_severe - pred_severe)
)


# ============================================================
# 12. RESULTS
# ============================================================

print("\n========================================")
print("        ETA PERFORMANCE")
print("========================================")

print(
    f"MAE: {eta_mae:.6f}"
)

print(
    f"R² : {eta_r2:.6f}"
)


print("\n========================================")
print("     PROBABILITY PERFORMANCE")
print("========================================")

print(
    f"Early MAE    : {early_mae:.6f}"
)

print(
    f"Moderate MAE : {moderate_mae:.6f}"
)

print(
    f"Severe MAE   : {severe_mae:.6f}"
)


print("\n========================================")
print("       MAXIMUM PROBABILITY ERROR")
print("========================================")

print(
    f"Early maximum    : {early_max:.6f}"
)

print(
    f"Moderate maximum : {moderate_max:.6f}"
)

print(
    f"Severe maximum   : {severe_max:.6f}"
)


# ============================================================
# 13. PROBABILITY SUM CHECK
# ============================================================

probability_sum = (
    pred_early
    + pred_moderate
    + pred_severe
)

max_sum_error = np.max(
    np.abs(probability_sum - 1)
)


print("\n========================================")
print("       PROBABILITY SUM CHECK")
print("========================================")

print(
    f"Maximum deviation from 1: "
    f"{max_sum_error:.12f}"
)


# ============================================================
# 14. MOST LIKELY CLASS
# ============================================================

true_class = np.argmax(
    np.column_stack([
        true_early,
        true_moderate,
        true_severe
    ]),
    axis=1
)

pred_class = np.argmax(
    np.column_stack([
        pred_early,
        pred_moderate,
        pred_severe
    ]),
    axis=1
)


accuracy = np.mean(
    true_class == pred_class
)


print("\n========================================")
print("       SEVERITY AGREEMENT")
print("========================================")

print(
    f"Most-likely severity agreement: "
    f"{accuracy:.6%}"
)