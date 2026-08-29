import cv2
import mediapipe as mp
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

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "poses"
)

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "pose_landmarker_full.task"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions


# ============================================================
# LOAD VIDEO MANIFEST
# ============================================================

df = pd.read_csv(MANIFEST_PATH)

print("========================================")
print("POSE EXTRACTION")
print("========================================")
print("Total videos:", len(df))
print("Output folder:", OUTPUT_DIR)


# ============================================================
# MEDIAPIPE OPTIONS
# ============================================================

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1
)


# ============================================================
# PROCESS VIDEOS
# ============================================================

successful = 0
failed = 0

for index, row in df.iterrows():

    video_path = PROJECT_DIR / row["video_path"]

    video_name = Path(row["video_filename"]).stem

    output_path = OUTPUT_DIR / f"{video_name}.npz"

    print()
    print("----------------------------------------")
    print(f"Video {index + 1}/{len(df)}")
    print("File:", row["video_filename"])

    # --------------------------------------------------------
    # Check video exists
    # --------------------------------------------------------

    if not video_path.exists():

        print("ERROR: Video does not exist:")
        print(video_path)

        failed += 1
        continue

    # --------------------------------------------------------
    # Open video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():

        print("ERROR: Could not open video")

        failed += 1
        continue

    # --------------------------------------------------------
    # Get video information
    # --------------------------------------------------------

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print("Total frames:", total_frames)
    print("FPS:", fps)

    # --------------------------------------------------------
    # Storage
    #
    # landmarks:
    # frames × 33 landmarks × 4 values
    #
    # values:
    # x, y, z, visibility
    # --------------------------------------------------------

    landmarks = []
    timestamps = []

    frame_number = 0
    detected_frames = 0

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Create a NEW PoseLandmarker for every video.
    #
    # MediaPipe VIDEO mode requires timestamps to increase
    # monotonically within one landmarker instance.
    # --------------------------------------------------------

    try:

        with PoseLandmarker.create_from_options(
            options
        ) as landmarker:

            # ------------------------------------------------
            # Process every frame
            # ------------------------------------------------

            while True:

                success, frame = cap.read()

                if not success:
                    break

                # --------------------------------------------
                # OpenCV uses BGR.
                # MediaPipe expects RGB.
                # --------------------------------------------

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # --------------------------------------------
                # Create MediaPipe image
                # --------------------------------------------

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                # --------------------------------------------
                # Timestamp for this frame
                # --------------------------------------------

                timestamp_ms = int(
                    frame_number * 1000 / fps
                )

                # --------------------------------------------
                # Run pose detection
                # --------------------------------------------

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # --------------------------------------------
                # If pose detected
                # --------------------------------------------

                if result.pose_landmarks:

                    # Take first detected person
                    pose = result.pose_landmarks[0]

                    frame_landmarks = []

                    # MediaPipe Pose = 33 landmarks
                    for landmark in pose:

                        frame_landmarks.append([
                            landmark.x,
                            landmark.y,
                            landmark.z,
                            landmark.visibility
                        ])

                    landmarks.append(
                        frame_landmarks
                    )

                    timestamps.append(
                        timestamp_ms
                    )

                    detected_frames += 1

                frame_number += 1

    except Exception as e:

        print("ERROR while processing video:")
        print(e)

        cap.release()

        failed += 1
        continue

    # --------------------------------------------------------
    # Close video
    # --------------------------------------------------------

    cap.release()

    # --------------------------------------------------------
    # Check whether any poses were detected
    # --------------------------------------------------------

    if len(landmarks) == 0:

        print("WARNING: No poses detected")

        failed += 1
        continue

    # --------------------------------------------------------
    # Convert landmarks to NumPy
    # --------------------------------------------------------

    landmarks_array = np.array(
        landmarks,
        dtype=np.float32
    )

    timestamps_array = np.array(
        timestamps,
        dtype=np.int64
    )

    # --------------------------------------------------------
    # Save pose data
    # --------------------------------------------------------

    np.savez_compressed(
        output_path,

        landmarks=landmarks_array,

        timestamps=timestamps_array,

        fps=np.float32(fps),

        total_frames=np.int32(
            total_frames
        ),

        detected_frames=np.int32(
            detected_frames
        ),

        subject_id=str(
            row["subject_id"]
        ),

        severity_label=str(
            row["severity_label"]
        ),

        video_filename=str(
            row["video_filename"]
        )
    )

    # --------------------------------------------------------
    # Detection statistics
    # --------------------------------------------------------

    detection_rate = (
        detected_frames / frame_number * 100
    )

    print(
        f"Frames: {frame_number} | "
        f"Detected: {detected_frames} | "
        f"Detection rate: {detection_rate:.2f}%"
    )

    print(
        "Landmark shape:",
        landmarks_array.shape
    )

    print(
        "Saved:",
        output_path
    )

    successful += 1


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("========================================")
print("POSE EXTRACTION COMPLETE")
print("========================================")

print("Successful:", successful)
print("Failed:", failed)
print("Total:", len(df))

print()
print("Pose files saved to:")
print(OUTPUT_DIR)