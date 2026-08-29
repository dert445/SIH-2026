from pathlib import Path
import pandas as pd
import re

# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = PROCESSED_DIR / "video_manifest.csv"


# ============================================================
# LABEL INFORMATION
# ============================================================

FOLDER_INFO = {
    "KOA_EL": {
        "population": "KOA",
        "severity_level": "EL",
        "severity_label": "Early",
        "severity_code": 1
    },

    "KOA_MD": {
        "population": "KOA",
        "severity_level": "MD",
        "severity_label": "Moderate",
        "severity_code": 2
    },

    "KOA_SV": {
        "population": "KOA",
        "severity_level": "SV",
        "severity_label": "Severe",
        "severity_code": 3
    },

    "NM": {
        "population": "NM",
        "severity_level": "NM",
        "severity_label": "Normal",
        "severity_code": 0
    }
}


# ============================================================
# FIND VIDEOS
# ============================================================

records = []

for folder_name, info in FOLDER_INFO.items():

    if folder_name == "NM":
        folder = RAW_DIR / "NM"
    else:
        folder = RAW_DIR / "KOA" / folder_name

    if not folder.exists():
        print(f"WARNING: Folder not found: {folder}")
        continue

    # IMPORTANT:
    # Only use *.MOV.
    # Windows is case-insensitive, so searching both
    # *.MOV and *.mov would find the same files twice.
    video_files = sorted(folder.glob("*.MOV"))

    print(f"{folder_name}: {len(video_files)} videos found")

    for video_file in video_files:

        filename = video_file.name

        # KOA:
        # 001_KOA_01_EL.MOV
        # 001_KOA_02_MD.MOV
        # 001_KOA_01_SV.MOV
        #
        # NM:
        # 001_NM_01.MOV
        # 001_NM_02.MOV

        match = re.match(
            r"(\d+)_(KOA|NM)_(\d+)(?:_(EL|MD|SV))?\.MOV$",
            filename,
            re.IGNORECASE
        )

        if not match:
            print(f"WARNING: Could not parse: {filename}")
            continue

        number = match.group(1)
        population_from_filename = match.group(2).upper()
        sequence_id = int(match.group(3))

        # ----------------------------------------------------
        # SUBJECT ID
        # ----------------------------------------------------
        #
        # KOA subjects are numbered separately within
        # Early / Moderate / Severe folders.
        #
        # Therefore:
        #
        # 001_KOA_EL
        # 001_KOA_MD
        # 001_KOA_SV
        #
        # are treated as different subjects.
        #
        # NM:
        # 001_NM
        # ----------------------------------------------------

        if population_from_filename == "KOA":
            subject_id = f"{number}_KOA_{info['severity_level']}"
        else:
            subject_id = f"{number}_NM"

        # ----------------------------------------------------
        # Relative path
        # ----------------------------------------------------

        relative_path = video_file.relative_to(PROJECT_DIR)

        # ----------------------------------------------------
        # Record
        # ----------------------------------------------------

        records.append({
            "subject_id": subject_id,
            "sequence_id": sequence_id,
            "video_filename": filename,
            "video_path": str(relative_path),
            "population": info["population"],
            "severity_level": info["severity_level"],
            "severity_label": info["severity_label"],
            "severity_code": info["severity_code"]
        })


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(records)


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    ["severity_code", "subject_id", "sequence_id"]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

df.to_csv(OUTPUT_FILE, index=False)


# ============================================================
# VALIDATION
# ============================================================

print("\n========================================")
print("VIDEO DATASET MANIFEST")
print("========================================")

print(f"\nTotal videos: {len(df)}")

print(f"Total subjects: {df['subject_id'].nunique()}")


print("\n========== VIDEOS BY CLASS ==========")

print(
    df["severity_label"]
    .value_counts()
    .sort_index()
)


print("\n========== SUBJECTS BY CLASS ==========")

print(
    df.groupby("severity_label")["subject_id"]
    .nunique()
    .sort_index()
)


print("\n========== VIDEOS PER SUBJECT ==========")

print(
    df.groupby("subject_id")
    .size()
    .value_counts()
    .sort_index()
)


print("\n========== DUPLICATE PATHS ==========")

print(
    df["video_path"].duplicated().sum()
)


print("\n========== FILE EXISTENCE ==========")

print(
    df["video_path"]
    .apply(lambda x: (PROJECT_DIR / x).exists())
    .value_counts()
)


print("\n========================================")
print(f"Saved to: {OUTPUT_FILE}")
print("========================================")