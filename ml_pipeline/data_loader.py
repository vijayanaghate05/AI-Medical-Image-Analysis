

from pathlib import Path
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
SEED = 42

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_images(folder):
    return sum(
        1
        for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_class_weights():
    train_dir = DATA_DIR / "train"

    counts = {
        index: count_images(train_dir / class_name)
        for index, class_name in enumerate(CLASS_NAMES)
    }

    total = sum(counts.values())

    if total == 0 or any(count == 0 for count in counts.values()):
        raise ValueError("Training dataset is empty or a class has no images.")

    return {
        index: total / (len(CLASS_NAMES) * count)
        for index, count in counts.items()
    }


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
