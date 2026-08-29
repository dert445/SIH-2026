import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("data/koa_synthetic_dataset.csv")


# ============================================================
# TARGET
# ============================================================

y = df["linear_predictor_eta"]


# ============================================================
# FEATURE SETS
# ============================================================

feature_sets = {

    "ALL FEATURES": [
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
    ],

    "REMOVE DERIVED FEATURES": [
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
        "occupation",
        "topology",
        "state",
        "district"
    ],

    "CORE FEATURES": [
        "age",
        "bmi",
        "occupation_risk_level",
        "sex",
        "occupation",
        "topology",
        "elevation_m"
    ],

    "PATIENT FEATURES": [
        "age",
        "bmi",
        "sex",
        "occupation"
    ],

    "TOP 3 FEATURES": [
        "age",
        "occupation_risk_level",
        "sex"
    ]
}


# ============================================================
# CATEGORICAL FEATURES
# ============================================================

all_categorical = [
    "sex",
    "bmi_category",
    "occupation",
    "topology",
    "state",
    "district"
]


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_all = df[feature_sets["ALL FEATURES"]]

X_train_index, X_test_index = train_test_split(
    np.arange(len(df)),
    test_size=0.20,
    random_state=42
)


# ============================================================
# RESULTS
# ============================================================

results = []


# ============================================================
# TEST EACH FEATURE SET
# ============================================================

for name, features in feature_sets.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    X = df[features]

    categorical_features = [
        feature
        for feature in features
        if feature in all_categorical
    ]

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

    X_train = X.iloc[X_train_index]
    X_test = X.iloc[X_test_index]

    y_train = y.iloc[X_train_index]
    y_test = y.iloc[X_test_index]

    print("Training...")

    pipeline.fit(X_train, y_train)

    eta_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        eta_pred
    )

    r2 = r2_score(
        y_test,
        eta_pred
    )

    # --------------------------------------------------------
    # Probability evaluation
    # --------------------------------------------------------

    actual_eta = y_test.values

    true_early = 1 / (
        1 + np.exp(actual_eta - 2.5)
    )

    true_severe = 1 / (
        1 + np.exp(4 - actual_eta)
    )

    true_moderate = (
        1
        - true_early
        - true_severe
    )

    pred_early = 1 / (
        1 + np.exp(eta_pred - 2.5)
    )

    pred_severe = 1 / (
        1 + np.exp(4 - eta_pred)
    )

    pred_moderate = (
        1
        - pred_early
        - pred_severe
    )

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

    agreement = np.mean(
        true_class == pred_class
    )

    results.append({
        "Model": name,
        "Features": len(features),
        "MAE": mae,
        "R2": r2,
        "Early_MAE": early_mae,
        "Moderate_MAE": moderate_mae,
        "Severe_MAE": severe_mae,
        "Severity_Agreement": agreement
    })


# ============================================================
# FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

print("\n\n")
print("=" * 90)
print("                    MODEL COMPARISON")
print("=" * 90)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)