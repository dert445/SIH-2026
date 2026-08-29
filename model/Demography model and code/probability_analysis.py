import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/koa_synthetic_dataset.csv")

# ============================================================
# 1. Check whether probabilities sum to 1
# ============================================================

probability_sum = (
    df["p_early"]
    + df["p_moderate"]
    + df["p_severe"]
)

print("=== PROBABILITY SUM ===")

print(
    probability_sum.describe()
)

print(
    "\nMaximum deviation from 1:",
    np.abs(probability_sum - 1).max()
)


# ============================================================
# 2. Relationship with linear predictor
# ============================================================

print("\n=== CORRELATION WITH LINEAR PREDICTOR ===")

print(
    df[
        [
            "linear_predictor_eta",
            "p_early",
            "p_moderate",
            "p_severe"
        ]
    ].corr().round(4)
)


# ============================================================
# 3. Range of linear predictor
# ============================================================

print("\n=== LINEAR PREDICTOR ===")

print(
    df["linear_predictor_eta"].describe()
)


# ============================================================
# 4. Probability statistics
# ============================================================

print("\n=== PROBABILITY STATISTICS ===")

print(
    df[
        [
            "p_early",
            "p_moderate",
            "p_severe"
        ]
    ].describe().round(4)
)


# ============================================================
# 5. Compare actual class with highest probability
# ============================================================

probability_prediction = (
    df[
        [
            "p_early",
            "p_moderate",
            "p_severe"
        ]
    ]
    .idxmax(axis=1)
    .map(
        {
            "p_early": 0,
            "p_moderate": 1,
            "p_severe": 2
        }
    )
)

print("\n=== PROBABILITY PREDICTION ===")

print(
    pd.crosstab(
        df["severity_code"],
        probability_prediction,
        rownames=["Actual"],
        colnames=["Highest Probability"]
    )
)


# ============================================================
# 6. Average probability vs actual frequency
# ============================================================

print("\n=== AVERAGE PROBABILITY VS ACTUAL FREQUENCY ===")

print(
    "Average p_early:",
    round(df["p_early"].mean(), 4)
)

print(
    "Actual Early:",
    round((df["severity_code"] == 0).mean(), 4)
)

print(
    "\nAverage p_moderate:",
    round(df["p_moderate"].mean(), 4)
)

print(
    "Actual Moderate:",
    round((df["severity_code"] == 1).mean(), 4)
)

print(
    "\nAverage p_severe:",
    round(df["p_severe"].mean(), 4)
)

print(
    "Actual Severe:",
    round((df["severity_code"] == 2).mean(), 4)
)