"""
preprocessing.py
================
Image resizing, normalization, label encoding, and train/val/test splitting
for the Crop Disease Detection project.

Author: Crop Disease Detection Project
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Configuration constants ───────────────────────────────────────────────────
IMAGE_SIZE    = (224, 224)   # Height × Width; 224 for MobileNetV2 / EfficientNet
NUM_CHANNELS  = 3            # RGB
BATCH_SIZE    = 32
TRAIN_SPLIT   = 0.70
VAL_SPLIT     = 0.15
TEST_SPLIT    = 0.15         # Automatically computed as 1 - TRAIN - VAL

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def load_and_preprocess_image(
    image_path: str,
    target_size: tuple = IMAGE_SIZE,
) -> np.ndarray:
    """
    Open one image, convert to RGB, resize, and normalise to [0, 1].

    Args:
        image_path  : Absolute path to the image file.
        target_size : (height, width) tuple for resizing.

    Returns:
        NumPy array of shape (H, W, 3) with float32 values in [0.0, 1.0].

    Raises:
        ValueError: If the image cannot be opened or processed.
    """
    try:
        img = Image.open(image_path).convert("RGB")
        img = img.resize((target_size[1], target_size[0]))  # PIL expects (W, H)
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr
    except Exception as exc:
        raise ValueError(
            f"Cannot preprocess image '{image_path}': {exc}"
        ) from exc


# ─────────────────────────────────────────────────────────────────────────────
def split_dataframe(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_SPLIT,
    val_ratio:   float = VAL_SPLIT,
) -> pd.DataFrame:
    """
    Stratified split of a flat DataFrame (no pre-existing split column).

    Args:
        df          : DataFrame with at minimum columns [image_path, label].
        train_ratio : Fraction for training set.
        val_ratio   : Fraction for validation set.

    Returns:
        Same DataFrame with an added 'split' column containing
        'train' | 'val' | 'test'.
    """
    test_ratio = round(1.0 - train_ratio - val_ratio, 4)
    df = df.copy()

    # First, carve out test set
    df_train_val, df_test = train_test_split(
        df,
        test_size=test_ratio,
        stratify=df["label"],
        random_state=SEED,
    )

    # Then split the remainder into train / val
    relative_val = val_ratio / (train_ratio + val_ratio)
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=relative_val,
        stratify=df_train_val["label"],
        random_state=SEED,
    )

    df_train = df_train.copy()
    df_val   = df_val.copy()
    df_test  = df_test.copy()

    df_train["split"] = "train"
    df_val["split"]   = "val"
    df_test["split"]  = "test"

    return pd.concat([df_train, df_val, df_test], ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
def preprocess_dataset(
    df: pd.DataFrame,
    target_size: tuple = IMAGE_SIZE,
    output_dir: str = "outputs",
) -> dict:
    """
    Full preprocessing pipeline: load images, encode labels, split, normalise.

    Args:
        df          : DataFrame from data_loading.load_dataset().
        target_size : Resize dimensions (H, W).
        output_dir  : Directory where class_names.json will be saved.

    Returns:
        Dictionary with keys:
            X_train, X_val, X_test  – float32 arrays shape (N, H, W, 3)
            y_train, y_val, y_test  – one-hot arrays shape (N, num_classes)
            class_names             – sorted list of class name strings
            class_weights           – dict for use in model.fit()
            label_encoder           – fitted sklearn LabelEncoder
    """

    print(f"\n{'=' * 60}")
    print("  Preprocessing Pipeline")
    print(f"{'=' * 60}")
    print(f"  Target image size : {target_size}")
    print(f"  Total records     : {len(df):,}")

    # ── Step 1: Encode labels ─────────────────────────────────────────────────
    le = LabelEncoder()
    le.fit(sorted(df["label"].unique()))
    class_names = list(le.classes_)
    num_classes = len(class_names)
    df = df.copy()
    df["class_index"] = le.transform(df["label"])

    print(f"  Number of classes : {num_classes}")

    # ── Step 2: Detect / create splits ────────────────────────────────────────
    if "split" not in df.columns or df["split"].isin(["all"]).all():
        print("  Performing stratified 70/15/15 split …")
        df = split_dataframe(df)
    else:
        # Map 'valid' → 'val' for consistency
        df["split"] = df["split"].replace({"valid": "val"})

    # Display split sizes
    for s in ["train", "val", "test"]:
        n = (df["split"] == s).sum()
        print(f"    {s:>5} set : {n:,} images")

    # ── Step 3: Class imbalance check ─────────────────────────────────────────
    class_counts = df[df["split"] == "train"]["label"].value_counts()
    max_count    = class_counts.max()
    min_count    = class_counts.min()
    imbalance_ratio = max_count / max(min_count, 1)

    if imbalance_ratio > 3:
        logger.warning(
            "Class imbalance detected: max=%d, min=%d (ratio=%.1f×). "
            "Consider using class_weights during training.",
            max_count, min_count, imbalance_ratio,
        )
    else:
        print(f"  Class balance OK (max/min ratio = {imbalance_ratio:.1f}×)")

    # ── Step 4: Load and preprocess images ────────────────────────────────────
    results = {}
    for split in ["train", "val", "test"]:
        subset  = df[df["split"] == split].reset_index(drop=True)
        n       = len(subset)
        X       = np.zeros((n, target_size[0], target_size[1], NUM_CHANNELS), dtype=np.float32)
        skipped = []

        print(f"\n  Loading {split} images ({n:,}) …")
        for i, row in tqdm(subset.iterrows(), total=n, desc=f"  [{split}]", ncols=80):
            try:
                X[i - subset.index[0]] = load_and_preprocess_image(row["image_path"], target_size)
            except ValueError as e:
                logger.warning("%s — skipping.", e)
                skipped.append(row["image_path"])

        if skipped:
            logger.warning("%d images skipped in '%s' split.", len(skipped), split)

        # One-hot encode labels
        y_int = subset["class_index"].values.astype(int)
        try:
            from tensorflow.keras.utils import to_categorical  # type: ignore
        except ImportError:
            try:
                from keras.utils import to_categorical  # type: ignore
            except ImportError:
                # Manual one-hot fallback
                def to_categorical(y, num_classes):
                    ohe = np.zeros((len(y), num_classes), dtype=np.float32)
                    ohe[np.arange(len(y)), y] = 1.0
                    return ohe

        y = to_categorical(y_int, num_classes=num_classes)

        print(f"    X_{split} shape : {X.shape}   values in [{X.min():.2f}, {X.max():.2f}]")
        print(f"    y_{split} shape : {y.shape}")

        results[f"X_{split}"] = X
        results[f"y_{split}"] = y

    # ── Step 5: Compute class weights ─────────────────────────────────────────
    train_labels = df[df["split"] == "train"]["class_index"].values
    cw_array = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_classes),
        y=train_labels,
    )
    class_weights = dict(enumerate(cw_array))
    results["class_weights"] = class_weights
    results["class_names"]   = class_names
    results["label_encoder"] = le

    # ── Step 6: Save class names JSON ─────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "class_names.json")
    try:
        with open(json_path, "w") as f:
            json.dump(class_names, f, indent=2)
        print(f"\n  Class names saved → {json_path}")
    except OSError as e:
        logger.error("Could not save class_names.json: %s", e)

    print(f"\n  Preprocessing complete ✓")
    print(f"{'=' * 60}\n")

    return results


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.data_loading import load_dataset

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "../PlantVillage"
    try:
        df = load_dataset(data_dir, splits=["train", "valid"])
        result = preprocess_dataset(df, target_size=(128, 128))
        print("X_train:", result["X_train"].shape)
        print("y_train:", result["y_train"].shape)
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
