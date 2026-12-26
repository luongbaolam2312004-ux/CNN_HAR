"""Evaluate a Keras checkpoint on the held-out HAR test split."""

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from .data.data_loader import CLASSES, create_dataset
from .train import DEFAULT_CHECKPOINT


def evaluate(model, dataset):
    confusion = tf.zeros((len(CLASSES), len(CLASSES)), dtype=tf.int32)
    for images, labels in dataset:
        logits = model(images, training=False)
        tf.debugging.assert_all_finite(logits, "Non-finite logits")
        predicted = tf.argmax(logits, axis=1, output_type=tf.int32)
        confusion += tf.math.confusion_matrix(labels, predicted, num_classes=len(CLASSES))
    return confusion.numpy()


def print_metrics(confusion):
    correct = confusion.diagonal()
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = correct / predicted.clip(min=1)
    recall = correct / support.clip(min=1)
    f1 = 2 * correct / (support + predicted).clip(min=1)
    total = confusion.sum()
    print(f"Test accuracy: {correct.sum()}/{total} ({correct.sum() / total:.2%})")
    print(f"Macro F1: {f1.mean():.4f}")
    print(f"{'Class':<10} {'Precision':>9} {'Recall':>9} {'F1':>9} {'Support':>9}")
    for index, label in enumerate(CLASSES):
        print(f"{label:<10} {precision[index]:>9.4f} {recall[index]:>9.4f} "
              f"{f1[index]:>9.4f} {support[index]:>9}")

    print("Confusion matrix (rows: actual; columns: predicted)")
    print(f"{'':<10}" + "".join(f"{label:>10}" for label in CLASSES))
    for label, counts in zip(CLASSES, confusion.tolist()):
        print(f"{label:<10}" + "".join(f"{count:>10}" for count in counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    model = keras.models.load_model(str(args.checkpoint), compile=False)
    print_metrics(evaluate(model, create_dataset("test", batch_size=args.batch_size)))


if __name__ == "__main__":
    main()
