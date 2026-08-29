import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("data/koa_synthetic_dataset.csv")

print("=" * 70)
print("             FINAL OSTEOARTHRITIS RISK MODEL")
print("=" * 70)


# ============================================================
# 2. DEFINE INPUT FEATURES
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


# ============================================================
# 3. LEAKAGE CHECK
# ============================================================

target_columns = [
    "linear_predictor_eta",
    "p_early",
    "p_moderate",
    "p_severe"
]

leakage = [feature for feature in features if feature in target_columns]

if leakage:
    raise ValueError(
        f"TARGET LEAKAGE DETECTED: {leakage}"
    )

print("\n✓ Leakage check passed")
print(f"✓ Number of input features: {len(features)}")


X = df[features]

# Target = underlying risk score
y = df["linear_predictor_eta"]


# ============================================================
# 4. CATEGORICAL FEATURES
# ============================================================

categorical_features = [
    "sex",
    "bmi_category",
    "occupation",
    "topology",
    "state",
    "district"
]


# ============================================================
# 5. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# ============================================================
# 6. RANDOM FOREST
# ============================================================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)


# ============================================================
# 7. COMPLETE PIPELINE
# ============================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# 9. TRAIN
# ============================================================

print("\nTraining Random Forest...")

pipeline.fit(X_train, y_train)

print("Training complete!")


# ============================================================
# 10. PREDICT ETA
# ============================================================

eta_pred = pipeline.predict(X_test)


# ============================================================
# 11. ETA PERFORMANCE
# ============================================================

mae = mean_absolute_error(y_test, eta_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, eta_pred)
)

r2 = r2_score(y_test, eta_pred)

max_error = np.max(
    np.abs(y_test.values - eta_pred)
)


print("\n" + "=" * 70)
print("                 ETA MODEL PERFORMANCE")
print("=" * 70)

print(f"MAE              : {mae:.6f}")
print(f"RMSE             : {rmse:.6f}")
print(f"R²               : {r2:.6f}")
print(f"Maximum Error    : {max_error:.6f}")


# ============================================================
# 12. CONVERT ETA → PROBABILITIES
# ============================================================

p_early_pred = (
    1 / (1 + np.exp(eta_pred - 2.5))
)

p_severe_pred = (
    1 / (1 + np.exp(4 - eta_pred))
)

p_moderate_pred = (
    1 - p_early_pred - p_severe_pred
)


# ============================================================
# 13. ACTUAL PROBABILITIES
# ============================================================

actual_test = df.loc[
    X_test.index
]

p_early_actual = actual_test["p_early"].values
p_moderate_actual = actual_test["p_moderate"].values
p_severe_actual = actual_test["p_severe"].values


# ============================================================
# 14. PROBABILITY ERRORS
# ============================================================

early_mae = mean_absolute_error(
    p_early_actual,
    p_early_pred
)

moderate_mae = mean_absolute_error(
    p_moderate_actual,
    p_moderate_pred
)

severe_mae = mean_absolute_error(
    p_severe_actual,
    p_severe_pred
)


print("\n" + "=" * 70)
print("             PROBABILITY MODEL PERFORMANCE")
print("=" * 70)

print(f"Early probability MAE    : {early_mae:.6f}")
print(f"Moderate probability MAE : {moderate_mae:.6f}")
print(f"Severe probability MAE   : {severe_mae:.6f}")


# ============================================================
# 15. PREDICTED SEVERITY
# ============================================================

probabilities_pred = np.column_stack([
    p_early_pred,
    p_moderate_pred,
    p_severe_pred
])

predicted_class_index = np.argmax(
    probabilities_pred,
    axis=1
)

severity_labels = np.array([
    "Early",
    "Moderate",
    "Severe"
])

predicted_severity = severity_labels[
    predicted_class_index
]


# ============================================================
# 16. ACTUAL SEVERITY
# ============================================================

probabilities_actual = np.column_stack([
    p_early_actual,
    p_moderate_actual,
    p_severe_actual
])

actual_class_index = np.argmax(
    probabilities_actual,
    axis=1
)

actual_severity = severity_labels[
    actual_class_index
]


# ============================================================
# 17. CLASSIFICATION METRICS
# ============================================================

accuracy = accuracy_score(
    actual_severity,
    predicted_severity
)

precision = precision_score(
    actual_severity,
    predicted_severity,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    actual_severity,
    predicted_severity,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    actual_severity,
    predicted_severity,
    average="weighted",
    zero_division=0
)


print("\n" + "=" * 70)
print("              SEVERITY CLASSIFICATION")
print("=" * 70)

print(f"Accuracy          : {accuracy:.6f}")
print(f"Weighted Precision: {precision:.6f}")
print(f"Weighted Recall   : {recall:.6f}")
print(f"Weighted F1       : {f1:.6f}")


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    actual_severity,
    predicted_severity,
    labels=["Early", "Moderate", "Severe"]
)

print("\n" + "=" * 70)
print("                 CONFUSION MATRIX")
print("=" * 70)

print("                 Predicted")
print("              Early Moderate Severe")
print(f"Actual Early   {cm[0, 0]:6d} {cm[0, 1]:8d} {cm[0, 2]:6d}")
print(f"Actual Moderate{cm[1, 0]:6d} {cm[1, 1]:8d} {cm[1, 2]:6d}")
print(f"Actual Severe  {cm[2, 0]:6d} {cm[2, 1]:8d} {cm[2, 2]:6d}")


# ============================================================
# 19. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("              CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        actual_severity,
        predicted_severity,
        labels=["Early", "Moderate", "Severe"],
        zero_division=0
    )
)


# ============================================================
# 20. RESULTS TABLE
# ============================================================

results = pd.DataFrame({
    "actual_eta": y_test.values,
    "predicted_eta": eta_pred,

    "actual_p_early": p_early_actual,
    "predicted_p_early": p_early_pred,

    "actual_p_moderate": p_moderate_actual,
    "predicted_p_moderate": p_moderate_pred,

    "actual_p_severe": p_severe_actual,
    "predicted_p_severe": p_severe_pred,

    "actual_severity": actual_severity,
    "predicted_severity": predicted_severity
})


# ============================================================
# 21. SEVERITY AGREEMENT
# ============================================================

severity_agreement = (
    results["actual_severity"]
    == results["predicted_severity"]
).mean()


print("\n" + "=" * 70)
print("                 FINAL AGREEMENT")
print("=" * 70)

print(
    f"Severity Agreement: {severity_agreement:.6%}"
)


# ============================================================
# 22. SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("                  SAMPLE PREDICTIONS")
print("=" * 70)

sample_columns = [
    "actual_eta",
    "predicted_eta",
    "predicted_p_early",
    "predicted_p_moderate",
    "predicted_p_severe",
    "actual_severity",
    "predicted_severity"
]

print(
    results[sample_columns]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# 23. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("                  FEATURE IMPORTANCE")
print("=" * 70)

feature_names = (
    pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = (
    pipeline
    .named_steps["model"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = (
    importance_df
    .sort_values(
        "importance",
        ascending=False
    )
)

print(
    importance_df
    .head(20)
    .to_string(index=False)
)


# ============================================================
# 24. SAVE MODEL
# ============================================================

model_path = "final_osteoarthritis_model.pkl"

joblib.dump(
    pipeline,
    model_path
)

print("\n" + "=" * 70)
print("                 MODEL SAVED")
print("=" * 70)

print(f"Saved as: {model_path}")


# ============================================================
# 25. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("                    FINAL SUMMARY")
print("=" * 70)

print(f"Input features       : {len(features)}")
print(f"Training samples     : {len(X_train)}")
print(f"Testing samples      : {len(X_test)}")
print(f"ETA MAE              : {mae:.6f}")
print(f"ETA RMSE             : {rmse:.6f}")
print(f"ETA R²               : {r2:.6f}")
print(f"Severity agreement   : {severity_agreement:.6%}")
print(f"Classification F1    : {f1:.6f}")
print(f"Model file           : {model_path}")

print("\nFINAL MODEL TRAINING COMPLETE.")