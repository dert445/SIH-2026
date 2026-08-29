import numpy as np
from pathlib import Path
import tensorflow as tf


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

MODEL_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODEL_DIR / "pose_lstm.keras"
LABEL_PATH = MODEL_DIR / "pose_labels.npy"

TRAIN_PATH = SEQUENCE_DIR / "train.npz"
TEST_PATH = SEQUENCE_DIR / "test.npz"


# ============================================================
# SETTINGS
# ============================================================

TARGET_FRAMES = 150
NUM_FEATURES = 231

EXPECTED_SEQUENCE_SHAPE = (
    TARGET_FRAMES,
    NUM_FEATURES
)


# ============================================================
# HEADER
# ============================================================

print("=" * 60)
print("POSE PREDICTION")
print("=" * 60)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("Loading model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded.")


# ============================================================
# LOAD LABELS
# ============================================================

if not LABEL_PATH.exists():
    raise FileNotFoundError(
        f"Label file not found:\n{LABEL_PATH}"
    )

classes = np.load(
    LABEL_PATH,
    allow_pickle=True
)

classes = [
    str(label)
    for label in classes
]

print()
print("Classes:")

for index, label in enumerate(classes):
    print(
        f"{index}: {label}"
    )


# ============================================================
# CHECK MODEL INPUT
# ============================================================

print()
print("Model input shape:")
print(model.input_shape)

expected_model_shape = (
    None,
    TARGET_FRAMES,
    NUM_FEATURES
)

if model.input_shape != expected_model_shape:

    raise ValueError(
        "Unexpected model input shape.\n"
        f"Expected: {expected_model_shape}\n"
        f"Got: {model.input_shape}"
    )


# ============================================================
# LOAD TRAINING SEQUENCES
# ============================================================

print()
print("=" * 60)
print("LOADING NORMALIZATION DATA")
print("=" * 60)

if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Training sequence file not found:\n{TRAIN_PATH}"
    )

train = np.load(
    TRAIN_PATH,
    allow_pickle=True
)

X_train = train["X"].astype(
    np.float32
)

print()
print(
    "Training sequences:",
    X_train.shape
)

if X_train.ndim != 3:

    raise ValueError(
        f"Invalid training data dimensions: "
        f"{X_train.shape}"
    )

if X_train.shape[1:] != EXPECTED_SEQUENCE_SHAPE:

    raise ValueError(
        "Invalid training sequence shape.\n"
        f"Expected: (*, {TARGET_FRAMES}, {NUM_FEATURES})\n"
        f"Got: {X_train.shape}"
    )


# ============================================================
# CALCULATE TRAINING NORMALIZATION
# ============================================================

print()
print(
    "Calculating mean and standard deviation "
    "from training data only..."
)

# IMPORTANT:
# Do NOT use keepdims=True here.
#
# We want:
#
# train_mean = (231,)
# train_std  = (231,)
#
# NOT:
#
# (1, 1, 231)
#
# Otherwise NumPy broadcasting creates an unwanted
# extra dimension.

train_mean = np.mean(
    X_train,
    axis=(0, 1)
).astype(
    np.float32
)

train_std = np.std(
    X_train,
    axis=(0, 1)
).astype(
    np.float32
)

train_std = np.where(
    train_std < 1e-6,
    1.0,
    train_std
).astype(
    np.float32
)

print(
    "Training mean shape:",
    train_mean.shape
)

print(
    "Training std shape:",
    train_std.shape
)

if train_mean.shape != (NUM_FEATURES,):

    raise ValueError(
        f"Invalid mean shape: {train_mean.shape}"
    )

if train_std.shape != (NUM_FEATURES,):

    raise ValueError(
        f"Invalid std shape: {train_std.shape}"
    )

print(
    "Normalization statistics ready."
)


# ============================================================
# NORMALIZE ONE SEQUENCE
# ============================================================

def normalize_sequence(sequence):

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Accept:
    #
    # (150, 231)
    #
    # or accidentally supplied:
    #
    # (1, 150, 231)
    #
    # --------------------------------------------------------

    if sequence.ndim == 3:

        if sequence.shape[0] != 1:

            raise ValueError(
                "Expected one sequence, "
                f"but received shape {sequence.shape}"
            )

        sequence = sequence[0]

    # --------------------------------------------------------
    # Shape check
    # --------------------------------------------------------

    if sequence.shape != EXPECTED_SEQUENCE_SHAPE:

        raise ValueError(
            "Invalid sequence shape.\n"
            f"Expected: {EXPECTED_SEQUENCE_SHAPE}\n"
            f"Got: {sequence.shape}"
        )

    # --------------------------------------------------------
    # NORMALIZATION
    #
    # sequence:
    # (150, 231)
    #
    # mean:
    # (231,)
    #
    # result:
    # (150, 231)
    # --------------------------------------------------------

    sequence = (
        sequence - train_mean
    ) / train_std

    sequence = np.nan_to_num(
        sequence,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # --------------------------------------------------------
    # Verify normalization did NOT change dimensions
    # --------------------------------------------------------

    if sequence.shape != EXPECTED_SEQUENCE_SHAPE:

        raise ValueError(
            "Normalization produced an unexpected shape.\n"
            f"Expected: {EXPECTED_SEQUENCE_SHAPE}\n"
            f"Got: {sequence.shape}"
        )

    return sequence.astype(
        np.float32
    )


# ============================================================
# PREDICT ONE SEQUENCE
# ============================================================

def predict_sequence(sequence):

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    sequence = normalize_sequence(
        sequence
    )

    # --------------------------------------------------------
    # Add ONE batch dimension ONLY
    #
    # Before:
    #
    # (150, 231)
    #
    # After:
    #
    # (1, 150, 231)
    # --------------------------------------------------------

    model_input = np.expand_dims(
        sequence,
        axis=0
    )

    print(
        "Model input shape:",
        model_input.shape
    )

    # --------------------------------------------------------
    # Final safety check
    # --------------------------------------------------------

    expected_input_shape = (
        1,
        TARGET_FRAMES,
        NUM_FEATURES
    )

    if model_input.shape != expected_input_shape:

        raise ValueError(
            "Invalid model input shape.\n"
            f"Expected: {expected_input_shape}\n"
            f"Got: {model_input.shape}"
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    probabilities = model.predict(
        model_input,
        verbose=0
    )[0]

    predicted_index = int(
        np.argmax(
            probabilities
        )
    )

    predicted_class = classes[
        predicted_index
    ]

    confidence = float(
        probabilities[
            predicted_index
        ]
    )

    return (
        predicted_class,
        confidence,
        probabilities
    )


# ============================================================
# LOAD TEST DATA
# ============================================================

print()
print("=" * 60)
print("TESTING PREDICTION")
print("=" * 60)

if not TEST_PATH.exists():

    raise FileNotFoundError(
        f"Test sequence file not found:\n{TEST_PATH}"
    )

test = np.load(
    TEST_PATH,
    allow_pickle=True
)

X_test = test["X"].astype(
    np.float32
)

y_test = test["y"]

print()
print(
    "Test sequences:",
    X_test.shape
)

print(
    "Test labels:",
    y_test.shape
)

if X_test.ndim != 3:

    raise ValueError(
        f"Invalid test data dimensions: "
        f"{X_test.shape}"
    )

if X_test.shape[1:] != EXPECTED_SEQUENCE_SHAPE:

    raise ValueError(
        "Invalid test sequence shape.\n"
        f"Expected: (*, {TARGET_FRAMES}, {NUM_FEATURES})\n"
        f"Got: {X_test.shape}"
    )


# ============================================================
# PREDICT TEST SET
# ============================================================

print()

correct = 0

for index in range(
    len(X_test)
):

    actual = str(
        y_test[index]
    )

    predicted, confidence, probabilities = (
        predict_sequence(
            X_test[index]
        )
    )

    if predicted == actual:
        correct += 1

    print(
        f"[{index + 1}/{len(X_test)}] "
        f"Actual: {actual:10s} | "
        f"Predicted: {predicted:10s} | "
        f"Confidence: {confidence * 100:.2f}%"
    )


# ============================================================
# FINAL ACCURACY
# ============================================================

accuracy = (
    correct / len(X_test)
)

print()
print("=" * 60)
print("PREDICTION COMPLETE")
print("=" * 60)

print()

print(
    f"Correct: {correct}/{len(X_test)}"
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print()
print("Done.")
