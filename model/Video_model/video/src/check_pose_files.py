from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent

MANIFEST_PATH = PROJECT_DIR / "data" / "processed" / "video_manifest.csv"
POSE_DIR = PROJECT_DIR / "data" / "processed" / "poses"

df = pd.read_csv(MANIFEST_PATH)

missing = []

for _, row in df.iterrows():

    video_name = Path(row["video_filename"]).stem
    pose_file = POSE_DIR / f"{video_name}.npz"

    if not pose_file.exists():
        missing.append(row["video_filename"])

print("========================================")
print("POSE FILE CHECK")
print("========================================")

print("Expected:", len(df))
print("Found:", len(df) - len(missing))
print("Missing:", len(missing))

if missing:
    print("\nMissing videos:")
    for video in missing:
        print(video)
else:
    print("\nALL POSE FILES PRESENT!")