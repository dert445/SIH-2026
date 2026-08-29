"""
X-ray Grade Classification - Training Script
Backbone: EfficientNetV2B0 (transfer learning, then fine-tuning)
Optimized for Apple Silicon (M4) via tensorflow-metal

ITERATION NOTES:
- v1: 5-way softmax classification @ 128px -> 45.0% exact acc, 74.8% within-1
- v2: regression head (Huber loss) @ 128px  -> 38.3% exact acc, 88.5% within-1
- v3: regression head (MSE loss) @ 128px    -> 36.8% exact acc, 88.5% within-1
  v2 vs v3 being nearly identical proves the loss function wasn't the
  bottleneck -- squared-error regression compresses predictions toward the
  conditional mean whenever the model has residual uncertainty, which is a
  structural property of regression, not something loss tuning fixes.
- v4 (this version): back to classification (higher raw accuracy, and the
  within-1-grade diagnostic can be computed from argmax predictions just as
  well -- it never actually required a regression head). Resolution raised
  128 -> 224, since v1-v3 all plateaued at nearly the same ceiling regardless
  of output head, suggesting the real bottleneck is upstream: fine anatomical
  detail (joint space narrowing, small osteophytes) that distinguishes
  adjacent KL grades is likely lost at 128px. 224px is EfficientNetV2B0's
  more typical operating resolution.
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# 0. Environment / GPU check
# ---------------------------------------------------------------------------
print("TensorFlow version:", tf.__version__)
print("Devices found:", tf.config.list_physical_devices())
print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))

# ---------------------------------------------------------------------------
# 1. Config
# ---------------------------------------------------------------------------
BASE_DIR = "xray"

TRAIN_CSV = os.path.join(BASE_DIR, "xray_train.csv")
VAL_CSV = os.path.join(BASE_DIR, "xray_val.csv")
TEST_CSV = os.path.join(BASE_DIR, "xray_test.csv")

# The CSV 'path' column already includes "archive/<split>/<class>/<file>.png",
# so the image dir for every split is just the project's xray/ folder.
TRAIN_IMG_DIR = BASE_DIR
VAL_IMG_DIR = BASE_DIR
TEST_IMG_DIR = BASE_DIR

IMG_HEIGHT = 224         # raised from 128 -- see iteration notes above
IMG_WIDTH = 224
NUM_CHANNELS = 3
BATCH_SIZE = 32          # if you hit memory pressure on 16GB unified memory
                          # at this resolution, drop this to 16-24 first
LABEL_COL = "grade"
PATH_COL = "path"

GRADE_MIN = 0
GRADE_MAX = 4             # KL grades are 0-4; used to clip/report error distance

PHASE1_EPOCHS = 15
PHASE2_EPOCHS = 40        # raised from 25 -- last run was still improving at epoch 25
PHASE1_LR = 1e-3
PHASE2_LR = 1e-5
FINE_TUNE_AT = -60       # raised from -30 -- give the model more capacity to fine-tune

MODEL_OUT = "optimized_xray_fine_tuned.keras"

# ---------------------------------------------------------------------------
# 2. Load CSVs
# ---------------------------------------------------------------------------
def load_df(csv_path, img_dir):
    df = pd.read_csv(csv_path)
    df["full_path"] = [os.path.join(img_dir, x) for x in df[PATH_COL]]
    return df

train_df = load_df(TRAIN_CSV, TRAIN_IMG_DIR)
val_df = load_df(VAL_CSV, VAL_IMG_DIR)
test_df = load_df(TEST_CSV, TEST_IMG_DIR)

NUM_CLASSES = train_df[LABEL_COL].nunique()

print("\nTrain class distribution:\n", train_df[LABEL_COL].value_counts(normalize=True))
print("\nVal class distribution:\n", val_df[LABEL_COL].value_counts(normalize=True))
print(f"\nNUM_CLASSES = {NUM_CLASSES}")

# Sanity check: do the first few image paths actually resolve?
missing = [p for p in train_df["full_path"].head(5) if not os.path.exists(p)]
if missing:
    print("\n[WARNING] These paths don't exist - check TRAIN_IMG_DIR / PATH_COL:")
    for m in missing:
        print("   ", m)

# ---------------------------------------------------------------------------
# 3. Class weights (handles imbalance without touching the data pipeline)
# ---------------------------------------------------------------------------
class_weights_arr = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df[LABEL_COL]),
    y=train_df[LABEL_COL],
)
class_weights = dict(enumerate(class_weights_arr))
print("\nClass weights:", class_weights)

# ---------------------------------------------------------------------------
# 4. tf.data pipeline
# ---------------------------------------------------------------------------
def process_path(file_path, label):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_png(img, channels=NUM_CHANNELS)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.keras.applications.efficientnet_v2.preprocess_input(img)
    return img, label

def create_dataset(df, is_training=False):
    ds = tf.data.Dataset.from_tensor_slices((df["full_path"].values, df[LABEL_COL].values))
    ds = ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    if is_training:
        ds = ds.shuffle(buffer_size=len(df))
    ds = ds.batch(BATCH_SIZE).prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds

train_ds = create_dataset(train_df, is_training=True)
val_ds = create_dataset(val_df, is_training=False)
test_ds = create_dataset(test_df, is_training=False)

# ---------------------------------------------------------------------------
# 5. Model - back to NUM_CLASSES-way classification
# ---------------------------------------------------------------------------
data_augmentation = tf.keras.models.Sequential([
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.15),
    tf.keras.layers.RandomFlip("horizontal"),
], name="augmentation")

base_model = tf.keras.applications.EfficientNetV2B0(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = tf.keras.layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, NUM_CHANNELS))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(NUM_CLASSES)(x)
model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

# ---------------------------------------------------------------------------
# 6. Phase 1: train the classification head (backbone frozen)
# ---------------------------------------------------------------------------
callbacks_phase1 = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
]

print("\nPhase 1: Training the classification head...")
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    callbacks=callbacks_phase1,
    class_weight=class_weights,
)

# ---------------------------------------------------------------------------
# 7. Phase 2: fine-tune the top of the backbone
# ---------------------------------------------------------------------------
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

callbacks_phase2 = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
    tf.keras.callbacks.ModelCheckpoint(MODEL_OUT, monitor="val_loss", save_best_only=True),
]

print("\nPhase 2: Fine-tuning the top layers of the backbone...")
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE2_EPOCHS,
    callbacks=callbacks_phase2,
    class_weight=class_weights,
)

# ---------------------------------------------------------------------------
# 8. Evaluate on the held-out test set
# ---------------------------------------------------------------------------
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

# ---------------------------------------------------------------------------
# 9. Per-class breakdown: confusion matrix + classification report +
#    the same off-by-N-grade diagnostic used in the regression experiments
#    (this doesn't require a regression head -- works on argmax predictions
#    just as well)
# ---------------------------------------------------------------------------
y_true = test_df[LABEL_COL].values
y_pred_logits = model.predict(test_ds)
y_pred = np.argmax(y_pred_logits, axis=1)

print("\nClassification report:")
print(classification_report(y_true, y_pred, digits=3))

cm = confusion_matrix(y_true, y_pred)
print("Confusion matrix (rows = actual grade, cols = predicted grade):")
print(cm)

off_by = np.abs(y_true - y_pred)
print("\nError distance distribution (|actual - predicted| grade):")
for d in sorted(np.unique(off_by)):
    pct = (off_by == d).mean() * 100
    print(f"  distance {d}: {pct:.1f}%")

within_one = (off_by <= 1).mean() * 100
print(f"\nWithin-1-grade accuracy: {within_one:.1f}%")

model.save(MODEL_OUT)
print(f"\nSaved model to {MODEL_OUT}")