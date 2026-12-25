
from pathlib import Path
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
SEED = 42

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def load_datasets(batch_size=BATCH_SIZE):
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        color_mode="rgb",
        class_names=CLASS_NAMES,
        label_mode="binary",
        shuffle=True,
        seed=SEED
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        color_mode="rgb",
        class_names=CLASS_NAMES,
        label_mode="binary",
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        color_mode="rgb",
        class_names=CLASS_NAMES,
        label_mode="binary",
        shuffle=False
    )

    print("\nClass mapping:")
    print("0 = NORMAL")
    print("1 = PNEUMONIA")

    return train_ds, val_ds, test_ds


def get_class_weights():
    # Calculated from training image counts only
    normal_count = 1147
    pneumonia_count = 3301

    total = normal_count + pneumonia_count

    return {
        0: total / (2 * normal_count),
        1: total / (2 * pneumonia_count)
    }
