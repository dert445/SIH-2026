import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
df = pd.read_csv("data/koa_synthetic_dataset.csv")


# Use the generated probabilities
X = df[
    [
        "p_early",
        "p_moderate",
        "p_severe"
    ]
]

y = df["severity_code"]


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

print("Training diagnostic model...")

model.fit(X_train, y_train)

print("Training complete!")


# Predictions
y_pred = model.predict(X_test)


# Results
print("\nAccuracy:")
print(f"{accuracy_score(y_test, y_pred):.4f}")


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