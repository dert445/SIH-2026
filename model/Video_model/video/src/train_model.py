import numpy as np
from pathlib import Path

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    LayerNormalization,
    GlobalAveragePooling1D
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)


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

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_PATH = SEQUENCE_DIR / "train.npz"
VAL_PATH = SEQUENCE_DIR / "validation.npz"
TEST_PATH = SEQUENCE_DIR / "test.npz"

MODEL_PATH = MODEL_DIR / "pose_lstm.keras"
LABEL_PATH = MODEL_DIR / "pose_labels.npy"

TRAIN_MEAN_PATH = MODEL_DIR / "train_mean.npy"
TRAIN_STD_PATH = MODEL_DIR / "train_std.npy"


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42

EPOCHS = 120
BATCH_SIZE = 8

LEARNING_RATE = 0.0002

AUGMENTATION_FACTOR = 4

np.random.seed(
    RANDOM_SEED
)

tf.random.set_seed(
    RANDOM_SEED
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("POSE MODEL TRAINING")
print("=" * 60)

print()
print("Loading datasets...")

train = np.load(
    TRAIN_PATH,
    allow_pickle=True
)

validation = np.load(
    VAL_PATH,
    allow_pickle=True
)

test = np.load(
    TEST_PATH,
    allow_pickle=True
)

X_train = train["X"].astype(
    np.float32
)

y_train = train["y"]

X_val = validation["X"].astype(
    np.float32
)

y_val = validation["y"]

X_test = test["X"].astype(
    np.float32
)

y_test = test["y"]


print()
print("TRAIN:", X_train.shape)
print("VALIDATION:", X_val.shape)
print("TEST:", X_test.shape)


# ============================================================
# BASIC DATA VALIDATION
# ============================================================

if X_train.ndim != 3:
    raise ValueError(
        f"Expected X_train to have 3 dimensions, "
        f"got {X_train.ndim}"
    )

if X_val.ndim != 3:
    raise ValueError(
        "Validation data must be 3-dimensional."
    )

if X_test.ndim != 3:
    raise ValueError(
        "Test data must be 3-dimensional."
    )

if X_train.shape[1:] != X_val.shape[1:]:
    raise ValueError(
        "Training and validation shapes do not match."
    )

if X_train.shape[1:] != X_test.shape[1:]:
    raise ValueError(
        "Training and test shapes do not match."
    )


# ============================================================
# LABEL ENCODING
# ============================================================

print()
print("=" * 60)
print("LABEL ENCODING")
print("=" * 60)

label_encoder = LabelEncoder()

all_labels = np.concatenate(
    [
        y_train,
        y_val,
        y_test
    ]
)

label_encoder.fit(
    all_labels
)

y_train_encoded = label_encoder.transform(
    y_train
)

y_val_encoded = label_encoder.transform(
    y_val
)

y_test_encoded = label_encoder.transform(
    y_test
)

classes = list(
    label_encoder.classes_
)

print()

for index, label in enumerate(classes):
    print(
        f"{index}: {label}"
    )


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print()
print("=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

for split_name, labels in [
    ("TRAIN", y_train_encoded),
    ("VALIDATION", y_val_encoded),
    ("TEST", y_test_encoded)
]:

    print()
    print(split_name)

    for class_index, class_name in enumerate(
        classes
    ):

        count = int(
            np.sum(
                labels == class_index
            )
        )

        print(
            f"{class_name:10s}: {count}"
        )


# ============================================================
# NORMALIZATION
# ============================================================

print()
print("=" * 60)
print("FEATURE NORMALIZATION")
print("=" * 60)

print(
    "Calculating statistics from TRAINING data only..."
)

train_mean = np.mean(
    X_train,
    axis=(0, 1),
    keepdims=True
)

train_std = np.std(
    X_train,
    axis=(0, 1),
    keepdims=True
)

train_std = np.where(
    train_std < 1e-6,
    1.0,
    train_std
)


# ============================================================
# SAVE NORMALIZATION STATISTICS
# ============================================================

np.save(
    TRAIN_MEAN_PATH,
    train_mean
)

np.save(
    TRAIN_STD_PATH,
    train_std
)

print()
print(
    "Training mean saved:"
)

print(
    TRAIN_MEAN_PATH
)

print(
    "Training std saved:"
)

print(
    TRAIN_STD_PATH
)


# ============================================================
# APPLY NORMALIZATION
# ============================================================

X_train = (
    X_train - train_mean
) / train_std

X_val = (
    X_val - train_mean
) / train_std

X_test = (
    X_test - train_mean
) / train_std


X_train = np.nan_to_num(
    X_train
)

X_val = np.nan_to_num(
    X_val
)

X_test = np.nan_to_num(
    X_test
)

print()
print(
    "Normalization complete."
)


# ============================================================
# CONTROLLED DATA AUGMENTATION
# ============================================================

print()
print("=" * 60)
print("CONTROLLED DATA AUGMENTATION")
print("=" * 60)


def augment_pose_sequence(
    sequence,
    rng
):
    """
    Conservative augmentation for pose sequences.

    Augmentations:
    - small Gaussian noise
    - small temporal shift
    - small scale change
    """

    augmented = sequence.copy()

    # --------------------------------------------------------
    # SMALL GAUSSIAN NOISE
    # --------------------------------------------------------

    noise = rng.normal(
        loc=0.0,
        scale=0.008,
        size=augmented.shape
    ).astype(
        np.float32
    )

    augmented += noise

    # --------------------------------------------------------
    # SMALL TEMPORAL SHIFT
    # --------------------------------------------------------

    shift = int(
        rng.integers(
            -5,
            6
        )
    )

    if shift > 0:

        augmented = np.concatenate(
            [
                augmented[shift:],

                np.repeat(
                    augmented[-1:],
                    shift,
                    axis=0
                )
            ],
            axis=0
        )

    elif shift < 0:

        shift = abs(shift)

        augmented = np.concatenate(
            [
                np.repeat(
                    augmented[:1],
                    shift,
                    axis=0
                ),

                augmented[:-shift]
            ],
            axis=0
        )

    # --------------------------------------------------------
    # SMALL SCALE CHANGE
    # --------------------------------------------------------

    scale = float(
        rng.uniform(
            0.98,
            1.02
        )
    )

    augmented *= scale

    return augmented.astype(
        np.float32
    )


rng = np.random.default_rng(
    RANDOM_SEED
)

augmented_sequences = []
augmented_labels = []


for sequence, label in zip(
    X_train,
    y_train_encoded
):

    # Original sample
    augmented_sequences.append(
        sequence
    )

    augmented_labels.append(
        label
    )

    # Augmented samples
    for _ in range(
        AUGMENTATION_FACTOR - 1
    ):

        augmented_sequences.append(
            augment_pose_sequence(
                sequence,
                rng
            )
        )

        augmented_labels.append(
            label
        )


X_train_augmented = np.asarray(
    augmented_sequences,
    dtype=np.float32
)

y_train_augmented = np.asarray(
    augmented_labels,
    dtype=np.int32
)

print(
    "Original training samples:",
    len(X_train)
)

print(
    "Augmented training samples:",
    len(X_train_augmented)
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print()
print("=" * 60)
print("CLASS WEIGHTS")
print("=" * 60)

class_indices = np.unique(
    y_train_encoded
)

weights = compute_class_weight(
    class_weight="balanced",
    classes=class_indices,
    y=y_train_encoded
)

class_weights = {
    int(class_index): float(weight)
    for class_index, weight
    in zip(
        class_indices,
        weights
    )
}

for class_index, weight in (
    class_weights.items()
):

    print(
        f"{classes[class_index]:10s}: "
        f"{weight:.4f}"
    )


# ============================================================
# BUILD MODEL
# ============================================================

print()
print("=" * 60)
print("BUILDING MODEL")
print("=" * 60)

sequence_length = X_train.shape[1]

num_features = X_train.shape[2]

num_classes = len(classes)


model = Sequential(
    [

        Input(
            shape=(
                sequence_length,
                num_features
            )
        ),

        # ----------------------------------------------------
        # FIRST BIDIRECTIONAL LSTM
        # ----------------------------------------------------

        Bidirectional(
            LSTM(
                96,
                return_sequences=True,
                dropout=0.20,
                recurrent_dropout=0.0
            )
        ),

        LayerNormalization(),

        # ----------------------------------------------------
        # SECOND BIDIRECTIONAL LSTM
        # ----------------------------------------------------

        Bidirectional(
            LSTM(
                48,
                return_sequences=True,
                dropout=0.20,
                recurrent_dropout=0.0
            )
        ),

        LayerNormalization(),

        # ----------------------------------------------------
        # TEMPORAL POOLING
        # ----------------------------------------------------

        GlobalAveragePooling1D(),

        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        Dense(
            48,
            activation="relu"
        ),

        Dropout(
            0.30
        ),

        Dense(
            24,
            activation="relu"
        ),

        Dropout(
            0.20
        ),

        Dense(
            num_classes,
            activation="softmax"
        )
    ]
)


# ============================================================
# COMPILE
# ============================================================

print()
print("=" * 60)
print("COMPILING MODEL")
print("=" * 60)

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE,
    clipnorm=1.0
)

model.compile(
    optimizer=optimizer,

    loss="sparse_categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    ModelCheckpoint(
        filepath=str(
            MODEL_PATH
        ),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=7,
        min_lr=1e-6,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        patience=20,
        min_delta=0.001,
        restore_best_weights=True,
        verbose=1
    )
]


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 60)
print("TRAINING")
print("=" * 60)

print()

print(
    "TEST DATA IS NOT USED FOR TRAINING OR MODEL SELECTION."
)

history = model.fit(

    X_train_augmented,

    y_train_augmented,

    validation_data=(
        X_val,
        y_val_encoded
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    shuffle=True,

    verbose=1
)


# ============================================================
# LOAD BEST MODEL
# ============================================================

print()
print("=" * 60)
print("LOADING BEST MODEL")
print("=" * 60)

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        "Best model checkpoint was not created."
    )

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

print(
    "Best validation-loss model loaded."
)


# ============================================================
# VALIDATION
# ============================================================

print()
print("=" * 60)
print("VALIDATION")
print("=" * 60)

val_loss, val_accuracy = (
    best_model.evaluate(
        X_val,
        y_val_encoded,
        verbose=0
    )
)

print(
    f"Validation loss: "
    f"{val_loss:.4f}"
)

print(
    f"Validation accuracy: "
    f"{val_accuracy * 100:.2f}%"
)


# ============================================================
# FINAL TEST
# ============================================================

print()
print("=" * 60)
print("FINAL TEST")
print("=" * 60)

test_loss, test_accuracy = (
    best_model.evaluate(
        X_test,
        y_test_encoded,
        verbose=0
    )
)

print(
    f"Test loss: "
    f"{test_loss:.4f}"
)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

probabilities = best_model.predict(
    X_test,
    verbose=0
)

predictions = np.argmax(
    probabilities,
    axis=1
)

print(
    classification_report(
        y_test_encoded,
        predictions,
        labels=np.arange(
            num_classes
        ),
        target_names=classes,
        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print()
print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    y_test_encoded,
    predictions,
    labels=np.arange(
        num_classes
    )
)

print()
print("Rows = actual")
print("Columns = predicted")
print()

print(
    "Classes:"
)

print(
    classes
)

print()

print(
    cm
)


# ============================================================
# SAVE LABELS
# ============================================================

np.save(
    LABEL_PATH,
    np.asarray(
        classes
    )
)

print()
print(
    "Labels saved:"
)

print(
    LABEL_PATH
)


# ============================================================
# FINAL SAVE
# ============================================================

best_model.save(
    MODEL_PATH
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 60)
print("MODEL TRAINING COMPLETE")
print("=" * 60)

print()

print("Model saved:")
print(
    MODEL_PATH
)

print()

print("Labels saved:")
print(
    LABEL_PATH
)

print()

print("Training mean saved:")
print(
    TRAIN_MEAN_PATH
)

print()

print("Training std saved:")
print(
    TRAIN_STD_PATH
)

print()

print(
    f"Validation accuracy: "
    f"{val_accuracy * 100:.2f}%"
)

print(
    f"Test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print()

print("Done.")
