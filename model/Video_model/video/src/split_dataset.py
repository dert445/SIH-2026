from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MANIFEST = PROJECT_DIR / "data" / "processed" / "video_manifest.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

# ============================================================
# LOAD MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST)

print("Total videos:", len(df))
print("Total subjects:", df["subject_id"].nunique())

# ============================================================
# CREATE SUBJECT-LEVEL TABLE
# ============================================================

subjects = df[
    ["subject_id", "severity_label", "severity_code"]
].drop_duplicates("subject_id")

print("\nSubjects by class:")
print(subjects["severity_label"].value_counts())

# ============================================================
# SPLIT SUBJECTS
#
# 70% train
# 15% validation
# 15% test
# ============================================================

train_subjects, temp_subjects = train_test_split(
    subjects,
    test_size=0.30,
    random_state=42,
    stratify=subjects["severity_label"]
)

val_subjects, test_subjects = train_test_split(
    temp_subjects,
    test_size=0.50,
    random_state=42,
    stratify=temp_subjects["severity_label"]
)

# ============================================================
# ADD SPLIT LABEL
# ============================================================

train_subjects = train_subjects.copy()
val_subjects = val_subjects.copy()
test_subjects = test_subjects.copy()

train_subjects["split"] = "train"
val_subjects["split"] = "validation"
test_subjects["split"] = "test"

subject_splits = pd.concat(
    [
        train_subjects,
        val_subjects,
        test_subjects
    ],
    ignore_index=True
)

# ============================================================
# ASSIGN EVERY VIDEO TO ITS SUBJECT'S SPLIT
# ============================================================

df = df.merge(
    subject_splits[["subject_id", "split"]],
    on="subject_id",
    how="left"
)

# ============================================================
# CREATE TRAIN / VALIDATION / TEST CSVs
# ============================================================

train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "val.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# Also save the subject-level split for verification
subject_splits.to_csv(
    OUTPUT_DIR / "subject_splits.csv",
    index=False
)

# ============================================================
# RESULTS
# ============================================================

print("\n========== SUBJECT SPLIT ==========")

print(
    subject_splits["split"].value_counts()
)

print("\n========== SUBJECTS BY CLASS ==========")

print(
    pd.crosstab(
        subject_splits["split"],
        subject_splits["severity_label"]
    )
)

print("\n========== VIDEOS BY SPLIT ==========")

print(
    df["split"].value_counts()
)

print("\n========== VIDEOS BY CLASS ==========")

print(
    pd.crosstab(
        df["split"],
        df["severity_label"]
    )
)

print("\n========== CHECK: SUBJECT LEAKAGE ==========")

train_ids = set(train_df["subject_id"])
val_ids = set(val_df["subject_id"])
test_ids = set(test_df["subject_id"])

print("Train AND Validation:", train_ids & val_ids)
print("Train AND Test:", train_ids & test_ids)
print("Validation AND Test:", val_ids & test_ids)

print("\n========== FILES CREATED ==========")

print(OUTPUT_DIR / "train.csv")
print(OUTPUT_DIR / "val.csv")
print(OUTPUT_DIR / "test.csv")
print(OUTPUT_DIR / "subject_splits.csv")