
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import json
from pathlib import Path

import tensorflow as tf

from ml_pipeline.data_loader import (
    load_datasets,
    get_class_weights
)
from ml_pipeline.model import build_model


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "backend" / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=5
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    args = parser.parse_args()

    # Confirm CPU execution
    tf.config.set_visible_devices([], "GPU")

    print("Loading datasets...")

    train_ds, val_ds, _ = load_datasets(
        batch_size=args.batch_size
    )

    train_ds = train_ds.prefetch(
        tf.data.AUTOTUNE
    )

    val_ds = val_ds.prefetch(
        tf.data.AUTOTUNE
    )

    print("\nBuilding DenseNet121...")

    model = build_model()
    model.summary()

    model_path = (
        MODEL_DIR / "densenet121_pneumonia.keras"
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(OUTPUT_DIR / "training_log.csv")
        )
    ]

    print("\nStarting CPU training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=get_class_weights(),
        callbacks=callbacks
    )

    history_path = OUTPUT_DIR / "training_history.json"

    with open(history_path, "w") as file:
        json.dump(
            {
                key: [float(value) for value in values]
                for key, values in history.history.items()
            },
            file,
            indent=4
        )

    print("\nTraining completed!")
    print(f"Best model: {model_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()
