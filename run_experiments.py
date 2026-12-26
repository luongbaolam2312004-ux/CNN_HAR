"""Re-evaluate HAR CNN checkpoints without training or modifying project files.

Place this script alongside the project's src/, dataset/ and checkpoints/.
Examples:
    python run_experiments.py exp01
    python run_experiments.py baseline
    python run_experiments.py exp03 --split test
    python run_experiments.py all
    python run_experiments.py all --split val
    python run_experiments.py exp06
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if ROOT.name == "src" and not (ROOT / "checkpoints").is_dir():
    ROOT = ROOT.parent

CONFIGS = {
    "baseline": ("dataset", "har_cnn_best.keras", "Original CNN"),
    "exp01": ("dataset_v1_1", "har_cnn_v1_1_best.keras", "Cleaned training data"),
    "exp02": ("dataset_v1_1_cropped", "har_cnn_exp02_best.keras", "Person cropping"),
    "exp03": ("dataset_v1_1", "har_cnn_exp03_best.keras", "Data augmentation"),
    "exp04": ("dataset_v1_2", "har_cnn_exp04_best.keras", "Targeted data improvement"),
    "exp05": ("dataset_v1_1", "har_cnn_exp05_best.keras", "Optimized augmentation"),
    "exp06": ("dataset", "har_cnn_exp06_best.keras", "Original data + augmentation"),
}
REPORT_EXPS = tuple(f"exp{i:02d}" for i in range(1, 6))
CLASSES_EXPECTED = ("standing", "sitting", "moving")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", nargs="?", default="all", type=str.lower,
                        choices=["all", *CONFIGS])
    parser.add_argument("--split", choices=["val", "test"],
                        help="Override the default evaluation split.")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.split == "test" and args.experiment not in ("baseline", "exp03"):
        parser.error("Test evaluation is restricted to baseline and selected EXP03.")
    return args


def plan(args):
    if args.experiment == "all":
        jobs = [(name, "val") for name in REPORT_EXPS]
        if args.split == "val":
            return [("baseline", "val"), *jobs]
        return [*jobs, ("baseline", "test"), ("exp03", "test")]
    default_split = "test" if args.experiment == "baseline" else "val"
    return [(args.experiment, args.split or default_split)]


def checkpoint_and_data(name, split):
    folder, filename, _ = CONFIGS[name]
    checkpoint = ROOT / "checkpoints" / filename
    dataset_dir = ROOT / folder
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    for label in CLASSES_EXPECTED:
        class_dir = dataset_dir / split / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing image folder: {class_dir}")
    return checkpoint, dataset_dir


def run_one(name, split, batch_size, tf, np, create_dataset):
    checkpoint, dataset_dir = checkpoint_and_data(name, split)
    label = name.upper()
    split_text = "Validation" if split == "val" else "Test"
    print("\n" + "=" * 74, flush=True)
    print(f"{label} | {split_text} | {CONFIGS[name][2]}", flush=True)
    print(f"Dataset: {dataset_dir.name} | Checkpoint: {checkpoint.name}", flush=True)
    model = tf.keras.models.load_model(str(checkpoint), compile=False)
    if tuple(model.input_shape) != (None, 224, 224, 3):
        raise ValueError(f"Unexpected input shape: {model.input_shape}")
    if tuple(model.output_shape) != (None, 3):
        raise ValueError(f"Unexpected output shape: {model.output_shape}")
    dataset = create_dataset(split, dataset_dir=dataset_dir, batch_size=batch_size)
    cm = np.zeros((3, 3), dtype=np.int64)
    for images, labels in dataset:
        logits = model(images, training=False)
        tf.debugging.assert_all_finite(logits, "Invalid model predictions")
        predictions = tf.argmax(logits, axis=1, output_type=tf.int32)
        cm += tf.math.confusion_matrix(labels, predictions, num_classes=3).numpy()
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    correct = cm.diagonal()
    total = int(cm.sum())
    if total != 45 or not np.array_equal(support, [15, 15, 15]):
        raise ValueError(f"Unexpected evaluation inventory: {total} images, "
                         f"class counts {support.tolist()}; expected 45 / 15 per class.")
    precision = correct / predicted.clip(min=1)
    recall = correct / support.clip(min=1)
    f1 = 2 * correct / (support + predicted).clip(min=1)
    accuracy = float(correct.sum() / total)
    macro_f1 = float(f1.mean())

    print(f"Model: {model.name} | Parameters: {model.count_params():,}")
    print(f"{split_text} Accuracy: {accuracy:.2%} ({correct.sum()}/{total})")
    print(f"Macro F1: {macro_f1:.2%}")
    print(f"{'Class':<12}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>10}")
    for i, cls in enumerate(CLASSES_EXPECTED):
        print(f"{cls:<12}{precision[i]:>12.2%}{recall[i]:>12.2%}"
              f"{f1[i]:>12.2%}{support[i]:>10}")
    print("\nConfusion matrix (rows: actual; columns: predicted)")
    print(f"{'':<12}" + "".join(f"{cls:>12}" for cls in CLASSES_EXPECTED))
    for cls, row in zip(CLASSES_EXPECTED, cm):
        print(f"{cls:<12}" + "".join(f"{int(v):>12}" for v in row))
    print(f"Recall Moving: {recall[2]:.2%}")
    print(f"Precision Sitting: {precision[1]:.2%}")
    print(f"Moving -> Sitting: {cm[2, 1]}")
    print(f"Incorrect predictions: {total - correct.sum()}")
    return name, split_text, accuracy, macro_f1, float(recall[2]), float(precision[1]), int(cm[2, 1])


def main():
    args = arguments()
    jobs = plan(args)
    if not (ROOT / "src" / "data" / "data_loader.py").is_file():
        print(f"ERROR: Project src/data/data_loader.py not found under {ROOT}.\n"
              "Place this file in the project root.", file=sys.stderr)
        return 1
    try:
        for name, split in jobs:
            checkpoint_and_data(name, split)
        sys.path.insert(0, str(ROOT))
        import tensorflow as tf
        import numpy as np
        from src.data.data_loader import CLASSES, create_dataset

        if tuple(CLASSES) != CLASSES_EXPECTED:
            raise ValueError(f"Class mapping mismatch: {CLASSES}; expected {CLASSES_EXPECTED}")
        results = []
        for name, split in jobs:
            results.append(run_one(name, split, args.batch_size, tf, np, create_dataset))
        print("\n" + "=" * 74)
        print("EVALUATION SUMMARY")
        print(f"{'Model':<12}{'Split':<12}{'Accuracy':>10}{'Macro F1':>10}"
              f"{'R Moving':>10}{'P Sitting':>11}{'M->S':>7}")
        for name, split, acc, f1, rm, ps, ms in results:
            print(f"{name.upper():<12}{split:<12}{acc:>10.2%}{f1:>10.2%}"
                  f"{rm:>10.2%}{ps:>11.2%}{ms:>7}")
        print("\nEvaluation completed. No training or checkpoint saving performed.")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
