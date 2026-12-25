
from pathlib import Path
import random
import shutil

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

CLASSES = ["NORMAL", "PNEUMONIA"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

VALIDATION_RATIO = 0.15
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


def get_images(folder):
    return [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]


def prepare_data():
    for class_name in CLASSES:
        train_class = TRAIN_DIR / class_name
        val_class = VAL_DIR / class_name

        if not train_class.exists() or not val_class.exists():
            raise FileNotFoundError(
                f"Missing folder for class: {class_name}"
            )

        # Return existing validation images to training
        for image in get_images(val_class):
            destination = train_class / image.name

            if destination.exists():
                raise FileExistsError(
                    f"Duplicate filename found: {image.name}"
                )

            shutil.move(str(image), str(destination))

        # Collect all training images
        images = get_images(train_class)
        random.shuffle(images)

        # Calculate validation size
        validation_count = round(
            len(images) * VALIDATION_RATIO
        )

        validation_images = images[:validation_count]

        # Move selected images into validation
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
