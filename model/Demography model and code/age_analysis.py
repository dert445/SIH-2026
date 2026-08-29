import pandas as pd
import numpy as np


df = pd.read_csv("data/koa_synthetic_dataset.csv")


# ============================================================
# AGE → ETA
# ============================================================

print("\n========================================")
print("             AGE ANALYSIS")
print("========================================")


age_stats = (
    df.groupby("age")["linear_predictor_eta"]
    .agg(["mean", "std", "min", "max", "count"])
    .reset_index()
)


print(age_stats.to_string(index=False))


# ============================================================
# LINEAR FIT
# ============================================================

x = df["age"].values
y = df["linear_predictor_eta"].values


linear_coeff = np.polyfit(x, y, 1)

linear_pred = (
    linear_coeff[0] * x
    + linear_coeff[1]
)


ss_res = np.sum(
    (y - linear_pred) ** 2
)

ss_tot = np.sum(
    (y - np.mean(y)) ** 2
)

linear_r2 = 1 - ss_res / ss_tot


print("\n========================================")
print("          LINEAR AGE MODEL")
print("========================================")

print(
    "Slope:",
    linear_coeff[0]
)

print(
    "Intercept:",
    linear_coeff[1]
)

print(
    "R²:",
    linear_r2
)


# ============================================================
# POLYNOMIAL FITS
# ============================================================

print("\n========================================")
print("       POLYNOMIAL AGE MODELS")
print("========================================")


for degree in [2, 3, 4, 5]:

    coefficients = np.polyfit(
        x,
        y,
        degree
    )

    polynomial = np.poly1d(coefficients)

    prediction = polynomial(x)

    ss_res = np.sum(
        (y - prediction) ** 2
    )

    r2 = 1 - ss_res / ss_tot

    print(
        f"Degree {degree}: R² = {r2:.6f}"
    )