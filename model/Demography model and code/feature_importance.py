import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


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
# 3. PREPROCESSING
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
# 4. RANDOM FOREST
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
# 5. TRAIN
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


print("Training model...")

pipeline.fit(X_train, y_train)

print("Training complete!")


# ============================================================
# 6. GET FEATURE NAMES
# ============================================================

feature_names = (
    pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)


# ============================================================
# 7. GET IMPORTANCES
# ============================================================

importances = (
    pipeline
    .named_steps["model"]
    .feature_importances_
)


importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})


importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)


# ============================================================
# 8. DISPLAY TOP FEATURES
# ============================================================

print("\n========================================")
print("       FEATURE IMPORTANCE")
print("========================================")

print(
    importance_df.head(30).to_string(index=False)
)


# ============================================================
# 9. AGGREGATE ONE-HOT FEATURES
# ============================================================

aggregated = {}

for feature, importance in zip(
    feature_names,
    importances
):

    # Remove preprocessing prefixes
    clean_name = feature.split("__")[-1]

    # Handle one-hot categorical variables
    base_name = clean_name

    for category in categorical_features:

        if clean_name.startswith(category + "_"):

            base_name = category
            break

    aggregated[base_name] = (
        aggregated.get(base_name, 0)
        + importance
    )


aggregated_df = pd.DataFrame(
    list(aggregated.items()),
    columns=["feature", "total_importance"]
)


aggregated_df = aggregated_df.sort_values(
    "total_importance",
    ascending=False
)


# ============================================================
# 10. DISPLAY AGGREGATED IMPORTANCE
# ============================================================

print("\n========================================")
print("   AGGREGATED FEATURE IMPORTANCE")
print("========================================")

print(
    aggregated_df.to_string(index=False)
)