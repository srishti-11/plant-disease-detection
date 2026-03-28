# model_training/train_model.py

import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# -------------------------
# CONFIG
# -------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "PlantVillage"
APP_DIR = BASE_DIR / "app"
APP_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Temporary short training (increase later if needed)
EPOCHS_HEAD = 1
EPOCHS_FINE = 1

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))

# -------------------------
# DATA LOADING
# -------------------------
if not DATASET_DIR.exists():
    raise FileNotFoundError(f"Dataset not found at: {DATASET_DIR}")

class_names = sorted([d.name for d in DATASET_DIR.iterdir() if d.is_dir()])
num_classes = len(class_names)
class_to_idx = {name: i for i, name in enumerate(class_names)}

image_paths = []
labels = []
valid_ext = {".jpg", ".jpeg", ".png"}

for cls in class_names:
    for p in (DATASET_DIR / cls).rglob("*"):
        if p.suffix.lower() in valid_ext:
            image_paths.append(str(p))
            labels.append(class_to_idx[cls])

image_paths = np.array(image_paths)
labels = np.array(labels)

print("Total images:", len(image_paths))
print("Total classes:", num_classes)

# -------------------------
# TRAIN / VAL / TEST SPLIT (80/10/10)
# -------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths, labels,
    test_size=0.20,
    random_state=SEED,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# -------------------------
# SAVE LABEL MAP
# -------------------------
with open(APP_DIR / "label_map.json", "w") as f:
    json.dump({i: name for i, name in enumerate(class_names)}, f)

print("Label map saved at:", APP_DIR / "label_map.json")

# -------------------------
# TF.DATA PIPELINE
# -------------------------
AUTOTUNE = tf.data.AUTOTUNE

def decode_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    return img, label

train_ds = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(2000, seed=SEED)
    .map(decode_image, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .map(decode_image, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

test_ds = (
    tf.data.Dataset.from_tensor_slices((X_test, y_test))
    .map(decode_image, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# -------------------------
# DATA AUGMENTATION
# -------------------------
data_aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
    layers.RandomBrightness(0.10),
])

# -------------------------
# MODEL: EfficientNetB0
# -------------------------
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3)
)

base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))
x = data_aug(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs, outputs)

# -------------------------
# CALLBACKS
# -------------------------
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(APP_DIR / "efficientnet_model.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        patience=2,
        factor=0.5,
        verbose=1
    ),
]

# -------------------------
# PHASE 1: TRAIN HEAD
# -------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Phase 1: Training head")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    callbacks=callbacks
)

# -------------------------
# PHASE 2: FINE-TUNING
# -------------------------
base_model.trainable = True
for layer in base_model.layers[:-25]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(5e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Phase 2: Fine-tuning")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    callbacks=callbacks
)

# -------------------------
# TEST EVALUATION
# -------------------------
print("Test evaluation:")
test_loss, test_acc = model.evaluate(test_ds)
print("Test accuracy:", float(test_acc))

# Force save
model.save(APP_DIR / "efficientnet_model.keras")
print("Model saved at:", APP_DIR / "efficientnet_model.keras")
