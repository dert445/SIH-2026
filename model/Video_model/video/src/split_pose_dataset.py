import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "pose_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "splits"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_PATH)

print("========================================")
print("SUBJECT-WISE DATASET SPLIT")
print("========================================")

print("Total pose files:", len(df))
print("Total subjects:", df["subject_id"].nunique())


# ============================================================
# GET UNIQUE SUBJECTS
# ============================================================

subjects = df["subject_id"].unique()

print()
print("Unique subjects:", len(subjects))


# ============================================================
# FIRST SPLIT
# TRAIN = 70%
# TEMP = 30%
# ============================================================

train_subjects, temp_subjects = train_test_split(
    subjects,
    test_size=(VALIDATION_SIZE + TEST_SIZE),
    random_state=RANDOM_STATE
)


# ============================================================
# SECOND SPLIT
# VALIDATION = 15%
# TEST = 15%
#
# TEMP is 30%, so split it 50/50
# ============================================================

validation_subjects, test_subjects = train_test_split(
    temp_subjects,
    test_size=0.50,
    random_state=RANDOM_STATE
)


# ============================================================
# CREATE SPLIT DATAFRAMES
# ============================================================

train_df = df[
    df["subject_id"].isin(train_subjects)
].copy()

validation_df = df[
    df["subject_id"].isin(validation_subjects)
].copy()

test_df = df[
    df["subject_id"].isin(test_subjects)
].copy()


# ============================================================
# ADD SPLIT COLUMN
# ============================================================

train_df["split"] = "train"
validation_df["split"] = "validation"
test_df["split"] = "test"


# ============================================================
# COMBINE
# ============================================================

all_splits = pd.concat(
    [
        train_df,
        validation_df,
        test_df
    ],
    ignore_index=True
)


# ============================================================
# SAVE
# ============================================================

train_path = OUTPUT_DIR / "train.csv"
validation_path = OUTPUT_DIR / "validation.csv"
test_path = OUTPUT_DIR / "test.csv"
combined_path = OUTPUT_DIR / "all_splits.csv"

train_df.to_csv(train_path, index=False)
validation_df.to_csv(validation_path, index=False)
test_df.to_csv(test_path, index=False)
all_splits.to_csv(combined_path, index=False)


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("SPLIT SUMMARY")
print("========================================")

print()
print("TRAIN")
print("Subjects:", train_df["subject_id"].nunique())
print("Videos:", len(train_df))

print()
print("VALIDATION")
print("Subjects:", validation_df["subject_id"].nunique())
print("Videos:", len(validation_df))

print()
print("TEST")
print("Subjects:", test_df["subject_id"].nunique())
print("Videos:", len(test_df))


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print()
print("========================================")
print("LABEL DISTRIBUTION")
print("========================================")

print()
print("TRAIN:")
print(train_df["severity_label"].value_counts())

print()
print("VALIDATION:")
print(validation_df["severity_label"].value_counts())

print()
print("TEST:")
print(test_df["severity_label"].value_counts())


# ============================================================
# CHECK FOR SUBJECT LEAKAGE
# ============================================================

train_set = set(train_subjects)
validation_set = set(validation_subjects)
test_set = set(test_subjects)

overlap_train_validation = (
    train_set & validation_set
)

overlap_train_test = (
    train_set & test_set
)

overlap_validation_test = (
    validation_set & test_set
)


print()
print("========================================")
print("LEAKAGE CHECK")
print("========================================")

print(
    "Train ∩ Validation:",
    len(overlap_train_validation)
)

print(
    "Train ∩ Test:",
    len(overlap_train_test)
)

print(
    "Validation ∩ Test:",
    len(overlap_validation_test)
)


# ============================================================
# FINAL CHECK
# ============================================================

if (
    len(overlap_train_validation) == 0
    and
    len(overlap_train_test) == 0
    and
    len(overlap_validation_test) == 0
):

    print()
    print("SUCCESS: No subject leakage detected.")

else:

    print()
    print("ERROR: Subject leakage detected!")


print()
print("========================================")
print("FILES SAVED")
print("========================================")

print(train_path)
print(validation_path)
print(test_path)
print(combined_path)

print()
print("Done.")