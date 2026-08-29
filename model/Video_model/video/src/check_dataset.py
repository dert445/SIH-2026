import pandas as pd
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_DIR = Path("../data")

KOA_DATASET = DATA_DIR / "KOA_dataset.csv"
NM_DATASET = DATA_DIR / "NM_dataset.csv"

# --------------------------------------------------
# Load datasets
# --------------------------------------------------

koa = pd.read_csv(KOA_DATASET)
nm = pd.read_csv(NM_DATASET)

# Add population label so we can combine them
koa["population"] = "KOA"
nm["population"] = "NM"

df = pd.concat([koa, nm], ignore_index=True)

# --------------------------------------------------
# Basic information
# --------------------------------------------------

print("\n========== DATASET SHAPE ==========")
print("Total videos:", len(df))
print("Total subjects:", df["subject_id"].nunique())

print("\n========== COLUMNS ==========")
print(df.columns.tolist())

# --------------------------------------------------
# Videos per population
# --------------------------------------------------

print("\n========== POPULATION ==========")
print(df["population"].value_counts())

# --------------------------------------------------
# Severity distribution
# --------------------------------------------------

print("\n========== SEVERITY ==========")
print(df["severity_label"].value_counts())

# --------------------------------------------------
# Videos per subject
# --------------------------------------------------

print("\n========== VIDEOS PER SUBJECT ==========")

videos_per_subject = df.groupby("subject_id").size()

print(videos_per_subject.value_counts().sort_index())

print("\nMinimum videos per subject:",
      videos_per_subject.min())

print("Maximum videos per subject:",
      videos_per_subject.max())

# --------------------------------------------------
# Missing values
# --------------------------------------------------

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# --------------------------------------------------
# Duplicate video records
# --------------------------------------------------

print("\n========== DUPLICATES ==========")

duplicates = df.duplicated(subset=["video_path"]).sum()

print("Duplicate video paths:", duplicates)

# --------------------------------------------------
# File existence according to CSV
# --------------------------------------------------

print("\n========== FILE EXISTENCE ==========")

if "file_exists" in df.columns:
    print(df["file_exists"].value_counts())

# --------------------------------------------------
# Movement direction
# --------------------------------------------------

if "sequence_direction" in df.columns:
    print("\n========== MOVEMENT DIRECTION ==========")
    print(df["sequence_direction"].value_counts())

# --------------------------------------------------
# Final summary
# --------------------------------------------------

print("\n========== SUMMARY ==========")

print("Total videos :", len(df))
print("Total people :", df["subject_id"].nunique())

print("\nDone.")

print("\n========== SUBJECT ID CHECK ==========")

print("KOA unique subjects:", koa["subject_id"].nunique())
print("NM unique subjects:", nm["subject_id"].nunique())

print("\nKOA subject IDs:")
print(koa["subject_id"].unique())

print("\nNM subject IDs:")
print(nm["subject_id"].unique())