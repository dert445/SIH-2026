import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)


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
y = df["severity_code"]


# ============================================================
# 3. COLUMNS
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
# 4. PREPROCESSORS
# ============================================================

# For Logistic Regression
logistic_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)


# For tree-based models
tree_preprocessor = ColumnTransformer(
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
# 5. MODELS
# ============================================================

models = {

    "Logistic Regression": Pipeline(
        steps=[
            ("preprocessor", logistic_preprocessor),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42
                )
            )
        ]
    ),

    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", tree_preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    ),

    "Gradient Boosting": Pipeline(
        steps=[
            ("preprocessor", tree_preprocessor),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    random_state=42
                )
            )
        ]
    )
}


# ============================================================
# 6. TRAIN / TEST SPLIT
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
# 7. TRAIN AND EVALUATE
# ============================================================

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Training...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))
    print("Macro F1:", round(macro_f1, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=[
                "Early",
                "Moderate",
                "Severe"
            ]
        )
    )