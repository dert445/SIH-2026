import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("data/koa_synthetic_dataset.csv")


# ============================================================
# 2. SELECT FEATURES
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
y = df["severity_code"]


# ============================================================
# 3. DEFINE COLUMNS
# ============================================================

categorical_features = [
    "sex",
    "bmi_category",
    "occupation",
    "topology",
    "state",
    "district"
]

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
    "diabetes"
]


# ============================================================
# 4. ENCODING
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
# 5. RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)


# ============================================================
# 6. COMPLETE PIPELINE
# ============================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ============================================================
# 7. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 8. TRAIN
# ============================================================

print("\nTraining Random Forest...")

pipeline.fit(X_train, y_train)

print("Training complete!")


# ============================================================
# 9. PREDICTIONS
# ============================================================

y_pred = pipeline.predict(X_test)


# ============================================================
# 10. EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:")
print(f"{accuracy:.4f}")


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Early", "Moderate", "Severe"]
    )
)


print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))