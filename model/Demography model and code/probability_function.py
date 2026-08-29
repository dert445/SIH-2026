import pandas as pd
import numpy as np


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("data/koa_synthetic_dataset.csv")

eta = df["linear_predictor_eta"].values


# ============================================================
# ORIGINAL PROBABILITIES
# ============================================================

original_early = df["p_early"].values
original_moderate = df["p_moderate"].values
original_severe = df["p_severe"].values


# ============================================================
# RECONSTRUCT PROBABILITIES FROM ETA
# ============================================================

calculated_early = 1 / (1 + np.exp(eta - 2.5))

calculated_severe = 1 / (1 + np.exp(4 - eta))

calculated_moderate = (
    1
    - calculated_early
    - calculated_severe
)


# ============================================================
# COMPARE
# ============================================================

early_error = np.abs(
    original_early - calculated_early
)

moderate_error = np.abs(
    original_moderate - calculated_moderate
)

severe_error = np.abs(
    original_severe - calculated_severe
)


print("=== FORMULA VERIFICATION ===")

print(
    "Maximum Early error:",
    round(early_error.max(), 6)
)

print(
    "Maximum Moderate error:",
    round(moderate_error.max(), 6)
)

print(
    "Maximum Severe error:",
    round(severe_error.max(), 6)
)


print("\nMean errors:")

print(
    "Early:",
    round(early_error.mean(), 6)
)

print(
    "Moderate:",
    round(moderate_error.mean(), 6)
)

print(
    "Severe:",
    round(severe_error.mean(), 6)
)


# ============================================================
# SHOW EXAMPLES
# ============================================================

print("\n=== EXAMPLES ===")

for i in range(10):

    print(
        f"\nη = {eta[i]:.4f}"
    )

    print(
        f"Original: "
        f"E={original_early[i]:.4f}, "
        f"M={original_moderate[i]:.4f}, "
        f"S={original_severe[i]:.4f}"
    )

    print(
        f"Calculated: "
        f"E={calculated_early[i]:.4f}, "
        f"M={calculated_moderate[i]:.4f}, "
        f"S={calculated_severe[i]:.4f}"
    )