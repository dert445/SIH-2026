import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
POSE_DIR = PROCESSED_DIR / "poses"
SEQUENCE_DIR = PROCESSED_DIR / "sequences"

SEQUENCE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT SPLITS
# ============================================================

TRAIN_CSV = PROCESSED_DIR / "train.csv"
VAL_CSV = PROCESSED_DIR / "val.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"


# ============================================================
# OUTPUTS
# ============================================================

TRAIN_OUTPUT = SEQUENCE_DIR / "train.npz"
VAL_OUTPUT = SEQUENCE_DIR / "validation.npz"
TEST_OUTPUT = SEQUENCE_DIR / "test.npz"


# ============================================================
# SETTINGS
# ============================================================

TARGET_FRAMES = 150
NUM_LANDMARKS = 33
RAW_FEATURES = 4

# 3 original coordinates
# 3 body-relative coordinates
# 1 visibility value
#
# Total = 7 features per landmark

FEATURES_PER_LANDMARK = 7

EXPECTED_FEATURES = NUM_LANDMARKS * FEATURES_PER_LANDMARK


# ============================================================
# LOAD POSE DATA
# ============================================================

def load_pose_file(pose_path):

    data = np.load(
        pose_path,
        allow_pickle=True
    )

    landmarks = data["landmarks"].astype(np.float32)

    timestamps = data["timestamps"].astype(np.float64)

    if landmarks.ndim != 3:
        raise ValueError(
            f"Invalid landmark dimensions: {landmarks.shape}"
        )

    if landmarks.shape[1] != NUM_LANDMARKS:
        raise ValueError(
            f"Expected {NUM_LANDMARKS} landmarks, "
            f"got {landmarks.shape[1]}"
        )

    if landmarks.shape[2] != RAW_FEATURES:
        raise ValueError(
            f"Expected {RAW_FEATURES} features per landmark, "
            f"got {landmarks.shape[2]}"
        )

    if len(landmarks) != len(timestamps):
        raise ValueError(
            "Landmark frame count and timestamp count differ."
        )

    return landmarks, timestamps


# ============================================================
# CREATE BODY-RELATIVE FEATURES
# ============================================================

def create_relative_features(landmarks):

    # --------------------------------------------------------
    # landmarks:
    #
    # frames x 33 x 4
    #
    # 0 = x
    # 1 = y
    # 2 = z
    # 3 = visibility
    # --------------------------------------------------------

    coordinates = landmarks[:, :, :3]
    visibility = landmarks[:, :, 3:4]

    # --------------------------------------------------------
    # HIP CENTER
    #
    # MediaPipe:
    # left hip  = 23
    # right hip = 24
    # --------------------------------------------------------

    left_hip = coordinates[:, 23, :]
    right_hip = coordinates[:, 24, :]

    hip_center = (
        left_hip + right_hip
    ) / 2.0

    hip_center = hip_center[:, np.newaxis, :]

    # --------------------------------------------------------
    # BODY-RELATIVE COORDINATES
    #
    # Translation is removed by subtracting the hip center.
    # We DO NOT divide by shoulder distance.
    #
    # This prevents very small shoulder distances from
    # creating extremely large values.
    # --------------------------------------------------------

    relative = coordinates - hip_center

    # --------------------------------------------------------
    # SAFE BODY-SCALE NORMALIZATION
    #
    # Use shoulder distance only as a scale reference,
    # but clamp it to a reasonable minimum.
    #
    # This prevents numerical explosions caused by noisy
    # or poorly detected shoulder landmarks.
    # --------------------------------------------------------

    left_shoulder = coordinates[:, 11, :]
    right_shoulder = coordinates[:, 12, :]

    shoulder_distance = np.linalg.norm(
        left_shoulder - right_shoulder,
        axis=1,
        keepdims=True
    )

    # Do not allow extremely small scale values.
    #
    # The normal MediaPipe coordinate range is approximately
    # normalized image coordinates, so 0.05 is a conservative
    # lower bound for this dataset.
    #
    # This prevents division by tiny noisy values.

    safe_scale = np.maximum(
        shoulder_distance,
        0.05
    )

    safe_scale = safe_scale[:, np.newaxis, :]

    relative_normalized = (
        relative / safe_scale
    )

    # --------------------------------------------------------
    # CLIP EXTREME VALUES
    #
    # Pose detections can occasionally contain extreme
    # outliers. Clip only the normalized relative features.
    #
    # This keeps the representation stable without changing
    # the original MediaPipe coordinates.
    # --------------------------------------------------------

    relative_normalized = np.clip(
        relative_normalized,
        -10.0,
        10.0
    )

    # --------------------------------------------------------
    # COMBINE FEATURES
    #
    # Original coordinates:
    #     x, y, z
    #
    # Body-relative normalized:
    #     x, y, z
    #
    # Visibility:
    #     visibility
    #
    # Total:
    #     3 + 3 + 1 = 7
    # --------------------------------------------------------

    features = np.concatenate(
        [
            coordinates,
            relative_normalized,
            visibility
        ],
        axis=2
    )

    return features.astype(np.float32)


# ============================================================
# RESAMPLE TO 150 FRAMES
# ============================================================

def resample_sequence(
    landmarks,
    timestamps,
    target_frames=TARGET_FRAMES
):

    if len(landmarks) == 0:
        raise ValueError(
            "No pose frames available."
        )

    # --------------------------------------------------------
    # Create 231-dimensional features
    # --------------------------------------------------------

    features = create_relative_features(
        landmarks
    )

    flattened = features.reshape(
        features.shape[0],
        EXPECTED_FEATURES
    )

    # --------------------------------------------------------
    # Remove invalid timestamps
    # --------------------------------------------------------

    valid = np.isfinite(timestamps)

    flattened = flattened[valid]
    timestamps = timestamps[valid]

    if len(flattened) == 0:
        raise ValueError(
            "No valid timestamps."
        )

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    order = np.argsort(timestamps)

    timestamps = timestamps[order]
    flattened = flattened[order]

    # --------------------------------------------------------
    # Remove duplicate timestamps
    # --------------------------------------------------------

    unique_timestamps, unique_indices = np.unique(
        timestamps,
        return_index=True
    )

    timestamps = unique_timestamps
    flattened = flattened[unique_indices]

    # --------------------------------------------------------
    # One-frame sequence
    # --------------------------------------------------------

    if len(flattened) == 1:

        return np.repeat(
            flattened,
            target_frames,
            axis=0
        ).astype(np.float32)

    # --------------------------------------------------------
    # Relative timestamps
    # --------------------------------------------------------

    timestamps = (
        timestamps - timestamps[0]
    )

    # --------------------------------------------------------
    # Target timestamps
    # --------------------------------------------------------

    target_times = np.linspace(
        timestamps[0],
        timestamps[-1],
        target_frames
    )

    # --------------------------------------------------------
    # Interpolate all 231 features
    # --------------------------------------------------------

    output = np.empty(
        (
            target_frames,
            EXPECTED_FEATURES
        ),
        dtype=np.float32
    )

    for feature_index in range(
        EXPECTED_FEATURES
    ):

        output[:, feature_index] = np.interp(
            target_times,
            timestamps,
            flattened[:, feature_index]
        )

    return output


# ============================================================
# PROCESS ONE SPLIT
# ============================================================

def process_split(
    csv_path,
    output_path,
    split_name
):

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Split file not found:\n{csv_path}"
        )

    df = pd.read_csv(csv_path)

    print()
    print("=" * 60)
    print(
        f"PROCESSING {split_name.upper()}"
    )
    print("=" * 60)

    print(
        "Videos in split:",
        len(df)
    )

    X = []
    y = []
    skipped = []

    for index, row in df.iterrows():

        video_filename = str(
            row["video_filename"]
        )

        pose_filename = (
            Path(video_filename).stem
            + ".npz"
        )

        pose_path = POSE_DIR / pose_filename

        print(
            f"[{index + 1}/{len(df)}] "
            f"{video_filename}"
        )

        # ----------------------------------------------------
        # Missing pose file
        # ----------------------------------------------------

        if not pose_path.exists():

            print(
                "  WARNING: Pose file missing"
            )

            skipped.append(
                video_filename
            )

            continue

        try:

            landmarks, timestamps = load_pose_file(
                pose_path
            )

            sequence = resample_sequence(
                landmarks,
                timestamps,
                TARGET_FRAMES
            )

            # ------------------------------------------------
            # Shape check
            # ------------------------------------------------

            if sequence.shape != (
                TARGET_FRAMES,
                EXPECTED_FEATURES
            ):

                raise ValueError(
                    "Unexpected sequence shape: "
                    f"{sequence.shape}"
                )

            # ------------------------------------------------
            # Numerical check
            # ------------------------------------------------

            if not np.all(
                np.isfinite(sequence)
            ):

                raise ValueError(
                    "Sequence contains NaN or infinite values."
                )

            X.append(sequence)

            y.append(
                str(
                    row["severity_label"]
                )
            )

        except Exception as error:

            print(
                "  WARNING:",
                error
            )

            skipped.append(
                video_filename
            )

    # --------------------------------------------------------
    # Make arrays
    # --------------------------------------------------------

    if len(X) == 0:

        raise RuntimeError(
            f"No usable sequences found for {split_name}."
        )

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    np.savez_compressed(
        output_path,
        X=X,
        y=y
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print(
        f"{split_name.upper()} RESULT"
    )

    print(
        "X shape:",
        X.shape
    )

    print(
        "y shape:",
        y.shape
    )

    print(
        "Classes:"
    )

    print(
        pd.Series(y).value_counts()
    )

    print(
        "Skipped:",
        len(skipped)
    )

    if skipped:

        print(
            "Skipped files:"
        )

        for filename in skipped:

            print(
                " ",
                filename
            )

    print(
        "Saved:",
        output_path
    )

    return X, y


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print(
        "POSE SEQUENCE PREPARATION"
    )
    print("=" * 60)

    print()
    print(
        "Existing train/validation/test splits are preserved."
    )

    print()
    print(
        "Target sequence shape:"
    )

    print(
        f"({TARGET_FRAMES}, {EXPECTED_FEATURES})"
    )

    print()
    print(
        "Features per landmark: 7"
    )

    print(
        "Original coordinates: x, y, z"
    )

    print(
        "Body-relative coordinates: x, y, z"
    )

    print(
        "Visibility: 1 feature"
    )

    print()
    print(
        "33 landmarks x 7 features = 231 features"
    )

    print()
    print(
        "One original video produces one sequence."
    )

    print(
        "No overlapping windows are generated."
    )

    # ========================================================
    # TRAIN
    # ========================================================

    train_X, train_y = process_split(
        TRAIN_CSV,
        TRAIN_OUTPUT,
        "train"
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    val_X, val_y = process_split(
        VAL_CSV,
        VAL_OUTPUT,
        "validation"
    )

    # ========================================================
    # TEST
    # ========================================================

    test_X, test_y = process_split(
        TEST_CSV,
        TEST_OUTPUT,
        "test"
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 60)
    print(
        "FINAL SEQUENCE DATASET"
    )
    print("=" * 60)

    print()
    print(
        "TRAIN:",
        train_X.shape
    )

    print(
        "VALIDATION:",
        val_X.shape
    )

    print(
        "TEST:",
        test_X.shape
    )

    print()

    print(
        "TRAIN classes:"
    )

    print(
        pd.Series(train_y).value_counts()
    )

    print()

    print(
        "VALIDATION classes:"
    )

    print(
        pd.Series(val_y).value_counts()
    )

    print()

    print(
        "TEST classes:"
    )

    print(
        pd.Series(test_y).value_counts()
    )

    print()
    print("=" * 60)
    print(
        "SEQUENCE PREPARATION COMPLETE"
    )
    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
