import numpy as np
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SEQUENCE_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "sequences"
)


# ============================================================
# LOAD
# ============================================================

train = np.load(
    SEQUENCE_DIR / "train.npz",
    allow_pickle=True
)

val = np.load(
    SEQUENCE_DIR / "validation.npz",
    allow_pickle=True
)

test = np.load(
    SEQUENCE_DIR / "test.npz",
    allow_pickle=True
)


# ============================================================
# CHECK
# ============================================================

for name, data in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:

    X = data["X"].astype(np.float32)
    y = data["y"]

    print()
    print("=" * 60)
    print(name)
    print("=" * 60)

    print("Shape:", X.shape)

    print(
        "NaN values:",
        np.isnan(X).sum()
    )

    print(
        "Infinite values:",
        np.isinf(X).sum()
    )

    print(
        "Minimum:",
        np.min(X)
    )

    print(
        "Maximum:",
        np.max(X)
    )

    print(
        "Mean:",
        np.mean(X)
    )

    print(
        "Standard deviation:",
        np.std(X)
    )

    print(
        "Exactly zero:",
        np.sum(X == 0)
    )

    print(
        "Non-zero percentage:",
        np.mean(X != 0) * 100
    )

    print()
    print("Labels:")

    unique, counts = np.unique(
        y,
        return_counts=True
    )

    for label, count in zip(
        unique,
        counts
    ):

        print(
            f"{label}: {count}"
        )


# ============================================================
# PER-SEQUENCE CHECK
# ============================================================

print()
print("=" * 60)
print("PER-SEQUENCE CHECK")
print("=" * 60)

X = train["X"].astype(np.float32)
y = train["y"]

for i in range(
    min(10, len(X))
):

    sequence = X[i]

    print()
    print(
        f"Sample {i + 1}"
    )

    print(
        "Label:",
        y[i]
    )

    print(
        "Mean:",
        np.mean(sequence)
    )

    print(
        "Std:",
        np.std(sequence)
    )

    print(
        "Min:",
        np.min(sequence)
    )

    print(
        "Max:",
        np.max(sequence)
    )

    print(
        "Zero values:",
        np.sum(sequence == 0)
    )


print()
print("=" * 60)
print("CHECK COMPLETE")
print("=" * 60)