import pandas as pd

# Load dataset
df = pd.read_csv("data/koa_synthetic_dataset.csv")


print("=== SEVERITY CODE VS PROBABILITIES ===")

print("\nAverage probabilities by actual severity:\n")

print(
    df.groupby("severity_label")[
        ["p_early", "p_moderate", "p_severe"]
    ]
    .mean()
    .round(4)
)


print("\n=== FIRST 20 PATIENTS ===")

print(
    df[
        [
            "severity_label",
            "severity_code",
            "p_early",
            "p_moderate",
            "p_severe"
        ]
    ].head(20).to_string(index=False)
)


print("\n=== PREDICTED CLASS FROM HIGHEST PROBABILITY ===")

probability_columns = [
    "p_early",
    "p_moderate",
    "p_severe"
]

predicted_from_probability = (
    df[probability_columns]
    .idxmax(axis=1)
    .map({
        "p_early": 0,
        "p_moderate": 1,
        "p_severe": 2
    })
)

print(
    "Agreement with severity_code:",
    (predicted_from_probability == df["severity_code"]).mean()
)


print("\n=== SEVERITY COUNTS ===")

print(df["severity_label"].value_counts())