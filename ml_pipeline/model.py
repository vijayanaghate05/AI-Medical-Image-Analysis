
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121


def build_model():
    inputs = layers.Input(shape=(224, 224, 3))

    # Conservative image augmentation
    x = layers.RandomRotation(0.03)(inputs)
    x = layers.RandomZoom(0.08)(x)

    # DenseNet121 preprocessing:
    # Converts RGB values from [0, 255] to [-1, 1]
    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1
    )(x)

    base_model = DenseNet121(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False

    x = base_model(x, training=False)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="pneumonia_probability"
    )(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    return model
