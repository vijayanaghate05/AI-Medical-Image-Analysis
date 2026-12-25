
from pathlib import Path
import random
import shutil

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

CLASSES = ["NORMAL", "PNEUMONIA"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

VALIDATION_RATIO = 0.15
RANDOM_SEED = 42


def get_images(folder):
    return [
        file for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]


def prepare_data():
    # Prevent accidentally splitting an existing dataset again.
    for class_name in CLASSES:
        val_class = VAL_DIR / class_name

        if not val_class.exists():
            raise FileNotFoundError(
                f"Missing validation folder: {val_class}"
            )

        if get_images(val_class):
            raise RuntimeError(
                "Validation images already exist. "
                "Preparation cancelled to protect the existing split."
            )

    rng = random.Random(RANDOM_SEED)

    for class_name in CLASSES:
        train_class = TRAIN_DIR / class_name
        val_class = VAL_DIR / class_name

        if not train_class.exists():
            raise FileNotFoundError(
                f"Missing training folder: {train_class}"
            )

        images = get_images(train_class)
        rng.shuffle(images)

        validation_count = round(
            len(images) * VALIDATION_RATIO
        )

        validation_images = images[:validation_count]

        for image in validation_images:
            shutil.move(
                str(image),
                str(val_class / image.name)
            )

        print(f"\n{class_name}")
        print(f"Training images: {len(images) - validation_count}")
        print(f"Validation images: {validation_count}")

    print("\nDataset preparation completed!")
    print("Test dataset was not modified.")


if __name__ == "__main__":
    prepare_data()
