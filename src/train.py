"""Train the Keras baseline and save the model with the lowest validation loss."""

import argparse
from pathlib import Path

from tensorflow import keras

from .data.data_loader import create_dataset
from .model import build_model

DEFAULT_CHECKPOINT = Path("checkpoints/har_cnn_best.keras")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    if args.checkpoint.suffix != ".keras":
        parser.error("--checkpoint must end in .keras.")

    keras.utils.set_random_seed(42)
    train = create_dataset("train", batch_size=args.batch_size)
    val = create_dataset("val", batch_size=args.batch_size)
    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = keras.callbacks.ModelCheckpoint(
        str(args.checkpoint), monitor="val_loss", mode="min", save_best_only=True,
    )
    model.fit(
        train, validation_data=val, epochs=args.epochs,
        callbacks=[checkpoint], shuffle=False, verbose=2,
    )
    print(f"Best checkpoint: {args.checkpoint.resolve()}")


if __name__ == "__main__":
    main()

