import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
from sklearn.linear_model import LinearRegression


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("data/koa_synthetic_dataset.csv")

X_age = df[["age"]].copy()
y = df["linear_predictor_eta"].values


# ============================================================
# BASELINE
# ============================================================

model = LinearRegression()
model.fit(X_age, y)

baseline_pred = model.predict(X_age)

baseline_r2 = r2_score(y, baseline_pred)

print("\n========================================")
print("             BASELINE")
print("========================================")

print(f"Linear age R²: {baseline_r2:.6f}")


# ============================================================
# SEARCH FOR AGE THRESHOLD
# ============================================================

results = []

for threshold in np.arange(30, 70.1, 0.1):

    age = df["age"].values

    indicator = (age >= threshold).astype(int)

    X = np.column_stack([
        age,
        indicator
    ])

    model = LinearRegression()
    model.fit(X, y)

    prediction = model.predict(X)

    r2 = r2_score(y, prediction)

    results.append(
        (
            threshold,
            r2,
            model.coef_[0],
            model.coef_[1],
            model.intercept_
        )
    )


results = pd.DataFrame(
    results,
    columns=[
        "threshold",
        "R2",
        "age_coefficient",
        "threshold_effect",
        "intercept"
    ]
)


# ============================================================
# BEST THRESHOLDS
# ============================================================

print("\n========================================")
print("        BEST AGE THRESHOLDS")
print("========================================")

print(
    results
    .sort_values("R2", ascending=False)
    .head(20)
    .to_string(index=False)
)


# ============================================================
# SPECIFIC 50-YEAR THRESHOLD
# ============================================================

row_50 = results.iloc[
    np.argmin(
        np.abs(
            results["threshold"] - 50
        )
    )
]

print("\n========================================")
print("          THRESHOLD = 50")
print("========================================")

print(
    f"R²: {row_50['R2']:.6f}"
)

print(
    f"Age coefficient: "
    f"{row_50['age_coefficient']:.6f}"
)

print(
    f"Threshold effect: "
    f"{row_50['threshold_effect']:.6f}"
)

print(
    f"Intercept: "
    f"{row_50['intercept']:.6f}"
)