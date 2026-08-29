import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MANIFEST_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "video_manifest.csv"
)

POSE_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "poses"
)

OUTPUT_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "pose_manifest.csv"
)


# ============================================================
# LOAD VIDEO MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST_PATH)

print("========================================")
print("CREATE POSE DATASET")
print("========================================")

print("Videos in original manifest:", len(df))
print("Pose directory:", POSE_DIR)


# ============================================================
# BUILD DATASET
# ============================================================

records = []

missing = []
invalid = []


for _, row in df.iterrows():

    video_filename = row["video_filename"]

    pose_filename = Path(video_filename).stem + ".npz"

    pose_path = POSE_DIR / pose_filename

    # --------------------------------------------------------
    # Check whether pose file exists
    # --------------------------------------------------------

    if not pose_path.exists():

        missing.append(video_filename)
        continue

    # --------------------------------------------------------
    # Check pose file
    # --------------------------------------------------------

    try:

        data = np.load(pose_path, allow_pickle=True)

        landmarks = data["landmarks"]

        # Expected:
        # frames × 33 landmarks × 4 values

        if landmarks.ndim != 3:
            invalid.append(video_filename)
            continue

        if landmarks.shape[1] != 33:
            invalid.append(video_filename)
            continue

        if landmarks.shape[2] != 4:
            invalid.append(video_filename)
            continue

        detected_frames = int(data["detected_frames"][()])

        total_frames = int(data["total_frames"][()])

        fps = float(data["fps"][()])

    except Exception as e:

        print(
            f"WARNING: Could not read {pose_filename}: {e}"
        )

        invalid.append(video_filename)
        continue

    # --------------------------------------------------------
    # Determine population
    # --------------------------------------------------------

    if "_NM_" in video_filename:
        population = "NM"

    elif "_KOA_" in video_filename:
        population = "KOA"

    else:
        population = "UNKNOWN"

    # --------------------------------------------------------
    # Store record
    # --------------------------------------------------------

    records.append({

        "video_filename": video_filename,

        "pose_filename": pose_filename,

        "pose_path":
            str(
                pose_path.relative_to(PROJECT_DIR)
            ).replace("\\", "/"),

        "subject_id": row["subject_id"],

        "severity_label": row["severity_label"],

        "population": population,

        "total_frames": total_frames,

        "detected_frames": detected_frames,

        "fps": fps,

        "detection_rate":
            detected_frames / total_frames
            if total_frames > 0 else 0.0
    })


# ============================================================
# CREATE DATAFRAME
# ============================================================

pose_df = pd.DataFrame(records)


# ============================================================
# SAVE
# ============================================================

pose_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("========================================")
print("POSE DATASET SUMMARY")
print("========================================")

print("Usable pose files:", len(pose_df))
print("Missing pose files:", len(missing))
print("Invalid pose files:", len(invalid))

print()
print("========== POPULATION ==========")

if len(pose_df) > 0:
    print(
        pose_df["population"].value_counts()
    )

print()
print("========== SEVERITY ==========")

if len(pose_df) > 0:
    print(
        pose_df["severity_label"].value_counts()
    )

print()
print("========== SUBJECTS ==========")

if len(pose_df) > 0:
    print(
        "Unique subjects:",
        pose_df["subject_id"].nunique()
    )

print()
print("========== POSE SHAPES ==========")

if len(pose_df) > 0:

    shapes = []

    for pose_filename in pose_df["pose_filename"]:

        path = POSE_DIR / pose_filename

        data = np.load(
            path,
            allow_pickle=True
        )

        shapes.append(
            data["landmarks"].shape
        )

    print("Example shape:", shapes[0])
    print("Unique shapes:", len(set(shapes)))


print()
print("========== MISSING ==========")

for filename in missing:
    print(filename)


print()
print("========== INVALID ==========")

for filename in invalid:
    print(filename)


print()
print("========================================")
print("POSE DATASET CREATED")
print("========================================")

print("Saved:")
print(OUTPUT_PATH)