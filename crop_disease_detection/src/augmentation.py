"""
augmentation.py
===============
Data augmentation pipeline for the Crop Disease Detection project.

Augmentation is applied ONLY to the training set.
Validation and test sets are NEVER augmented.

Author: Crop Disease Detection Project
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend — safe for servers
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
def build_augmentation_layer():
    """
    Builds a Keras Sequential augmentation sub-model using tf.keras.layers.
    This is the modern approach: augmentation is part of the model graph and
    executed on the GPU during training (no extra CPU overhead).

    Returns:
        tf.keras.Sequential — augmentation model (call with training=True).
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError("TensorFlow is required for augmentation.") from e

    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),          # Horizontal mirror
            tf.keras.layers.RandomRotation(0.1),               # ±36° rotation
            tf.keras.layers.RandomZoom(0.15),                  # ±15% zoom
            tf.keras.layers.RandomTranslation(0.1, 0.1),       # ±10% shift
            tf.keras.layers.RandomBrightness(0.1),             # ±10% brightness
            tf.keras.layers.RandomContrast(0.1),               # ±10% contrast
        ],
        name="data_augmentation",
    )
    return data_augmentation


# ─────────────────────────────────────────────────────────────────────────────
def build_imagedatagenerator_pipeline():
    """
    Alternative: returns Keras ImageDataGenerator objects for train and val/test.
    Use this if you prefer the generator-based approach (flow_from_directory).

    Returns:
        (train_datagen, val_test_datagen) tuple of ImageDataGenerator objects.
    """
    try:
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
    except ImportError:
        from keras.preprocessing.image import ImageDataGenerator  # type: ignore

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        horizontal_flip=True,
        vertical_flip=False,         # Not natural for leaf images
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )

    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    return train_datagen, val_test_datagen


# ─────────────────────────────────────────────────────────────────────────────
def create_tf_dataset(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 32,
    augment: bool = False,
    shuffle: bool = True,
) -> "tf.data.Dataset":
    """
    Creates a tf.data.Dataset from numpy arrays, with optional augmentation.

    Args:
        X         : Float32 array of shape (N, H, W, C), values in [0, 1].
        y         : One-hot array of shape (N, num_classes).
        batch_size: Number of samples per batch.
        augment   : If True, apply random augmentations to every batch.
        shuffle   : If True, shuffle the dataset before each epoch.

    Returns:
        A batched and optionally augmented tf.data.Dataset.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError("TensorFlow is required to build tf.data.Dataset.") from e

    dataset = tf.data.Dataset.from_tensor_slices((X, y))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(X), seed=SEED, reshuffle_each_iteration=True)

    dataset = dataset.batch(batch_size)

    if augment:
        aug_layer = build_augmentation_layer()

        @tf.function
        def apply_aug(images, labels):
            return aug_layer(images, training=True), labels

        dataset = dataset.map(apply_aug, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


# ─────────────────────────────────────────────────────────────────────────────
def visualise_augmented_samples(
    X_train: np.ndarray,
    class_names: list,
    y_train: np.ndarray,
    save_path: str = "reports/figures/augmented_samples.png",
    n_images: int = 5,
    n_aug: int = 5,
) -> None:
    """
    Generates a grid showing the original image alongside n_aug augmented versions.

    Args:
        X_train    : Training images array (N, H, W, 3) in [0, 1].
        class_names: Ordered list of class name strings.
        y_train    : One-hot labels array (N, num_classes).
        save_path  : Where to save the output PNG.
        n_images   : Number of source images to sample.
        n_aug      : Number of augmented versions to show per source image.
    """
    try:
        import tensorflow as tf
    except ImportError:
        print("[WARNING] TensorFlow not available — skipping augmentation visualisation.")
        return

    aug_layer = build_augmentation_layer()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Pick random source images
    rng = np.random.default_rng(SEED)
    indices = rng.choice(len(X_train), size=n_images, replace=False)

    fig, axes = plt.subplots(
        n_images,
        n_aug + 1,
        figsize=(3 * (n_aug + 1), 3 * n_images),
    )

    if n_images == 1:
        axes = [axes]

    for row, idx in enumerate(indices):
        img = X_train[idx]
        class_idx = np.argmax(y_train[idx])
        class_label = class_names[class_idx] if class_idx < len(class_names) else str(class_idx)
        short_label = class_label.split("___")[-1] if "___" in class_label else class_label

        # Original image in column 0
        axes[row][0].imshow(img)
        axes[row][0].set_title("Original\n" + short_label, fontsize=8, color="navy")
        axes[row][0].axis("off")

        # Augmented versions in columns 1..n_aug
        img_tensor = tf.expand_dims(img, axis=0)  # (1, H, W, 3)
        for col in range(1, n_aug + 1):
            aug_img = aug_layer(img_tensor, training=True)[0].numpy()
            aug_img = np.clip(aug_img, 0.0, 1.0)
            axes[row][col].imshow(aug_img)
            axes[row][col].set_title(f"Aug #{col}", fontsize=8, color="darkgreen")
            axes[row][col].axis("off")

    plt.suptitle("Data Augmentation Samples", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    try:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"  Augmented samples grid saved → {save_path}")
    except OSError as e:
        print(f"[WARNING] Could not save augmented samples: {e}")
    finally:
        plt.close(fig)
