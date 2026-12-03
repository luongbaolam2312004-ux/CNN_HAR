"""TensorFlow datasets for the existing HAR splits."""

from pathlib import Path

import tensorflow as tf

from .preprocessing import IMAGE_SIZE, preprocess_image

CLASSES = ("standing", "sitting", "moving")
CLASS_TO_IDX = {label: index for index, label in enumerate(CLASSES)}
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
IMAGE_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 3)


def _preprocess(path, label):
    def read_image(path_bytes):
        return preprocess_image(path_bytes.decode("utf-8"))

    image = tf.numpy_function(read_image, [path], tf.float32)
    return tf.ensure_shape(image, IMAGE_SHAPE), label


def create_dataset(split, dataset_dir=DEFAULT_DATASET_DIR, *, batch_size=32, seed=42):
    if split not in SPLITS:
        raise ValueError(f"Expected one of {SPLITS}, got {split!r}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    paths, labels = [], []
    for label, index in CLASS_TO_IDX.items():
        folder = Path(dataset_dir) / split / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing HAR class directory: {folder}")
        images = sorted(
            str(path) for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"No supported images in HAR class directory: {folder}")
        paths.extend(images)
        labels.extend([index] * len(images))

    dataset = tf.data.Dataset.from_tensor_slices((paths, tf.constant(labels, tf.int32)))
    if split == "train":
        dataset = dataset.shuffle(len(paths), seed=seed)
    return dataset.map(_preprocess, num_parallel_calls=tf.data.AUTOTUNE).batch(
        batch_size
    ).prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    for split in SPLITS:
        images, labels = next(iter(create_dataset(split)))
        print(f"{split}: batch={tuple(images.shape)}, "
              f"images={images.dtype.name}, labels={labels.dtype.name}")
