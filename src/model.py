"""Keras CNN for the HAR image classes."""

from tensorflow import keras

from .data.data_loader import CLASSES, IMAGE_SHAPE


def build_model():
    layers = keras.layers
    return keras.Sequential([
        keras.Input(shape=IMAGE_SHAPE),
        layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.AveragePooling2D(pool_size=7),
        layers.Flatten(),
        layers.Dense(len(CLASSES)),
    ], name="har_cnn")

