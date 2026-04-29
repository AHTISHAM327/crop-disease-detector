"""
data_loading.py
===============
Dataset discovery and loading for the Crop Disease Detection project.

Responsibilities:
  1. Accept a root dataset path as argument
  2. Walk the directory and detect class names from folder names
  3. Count the number of valid images per class
  4. Check every image can be opened (skip and log corrupt files)
  5. Return a DataFrame with columns: [image_path, label, class_index, split]
  6. Print a clean summary: total images, num classes, class names
  7. Warn if any class has fewer than 50 images

Author: Crop Disease Detection Project
"""

import os
import logging
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ── Global seed ──────────────────────────────────────────────────────────────
SEED = 42

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Supported image extensions ────────────────────────────────────────────────
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


# ─────────────────────────────────────────────────────────────────────────────
def _is_valid_image(path: str) -> bool:
    """
    Try to open an image with PIL to verify it is not corrupted.

    Args:
        path: Absolute path to the image file.

    Returns:
        True if the image can be opened and verified, False otherwise.
    """
    try:
        with Image.open(path) as img:
            img.verify()  # Checks integrity without fully decoding
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
def load_dataset(data_dir: str, splits: list = ["train", "valid"]) -> pd.DataFrame:
    """
    Loads image paths and labels from a directory with class subfolders.

    The function supports two dataset layouts:
      A) data_dir/
           <split>/
             <class_name>/
               image.jpg  ...
      B) data_dir/
           <class_name>/
               image.jpg  ...   (no explicit split folders)

    In layout B the images will be assigned split='all' and the caller
    should perform a manual train/val/test split afterwards.

    Args:
        data_dir  : Root path to the dataset.
        splits    : List of split folder names to look for (e.g. ['train', 'valid']).
                    Pass an empty list to force layout-B detection.

    Returns:
        pd.DataFrame with columns:
            image_path   (str)   – absolute path to the image file
            label        (str)   – class name derived from the folder name
            class_index  (int)   – integer-encoded label (sorted alphabetically)
            split        (str)   – 'train' | 'valid' | 'test' | 'all'

    Raises:
        FileNotFoundError : If data_dir does not exist.
        ValueError        : If no valid images are found, or fewer than 2 classes.
    """

    # ── 1. Validate root directory ────────────────────────────────────────────
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: '{data_dir}'\n"
            "Please check that DATA_DIR in config.yaml is correct."
        )

    print(f"\n{'=' * 60}")
    print("  Crop Disease Detection — Dataset Loader")
    print(f"{'=' * 60}")
    print(f"  Root directory : {data_dir}")

    records = []          # Will accumulate {image_path, label, split} dicts
    corrupt_files = []    # Track corrupt/unreadable images
    split_class_counts = {}  # split → {class_name: count}

    # ── 2. Detect layout ─────────────────────────────────────────────────────
    # Check if any of the requested split sub-directories exist
    detected_splits = [
        s for s in splits if os.path.isdir(os.path.join(data_dir, s))
    ]

    if detected_splits:
        # Layout A — split folders present
        print(f"  Detected splits : {detected_splits}")
        layout = "A"
    else:
        # Layout B — flat class-folder structure (no explicit splits)
        print("  No split sub-directories found — treating all images as one pool.")
        detected_splits = ["all"]
        layout = "B"

    # ── 3. Walk directory ────────────────────────────────────────────────────
    all_class_names = set()

    for split in detected_splits:
        split_dir = os.path.join(data_dir, split) if layout == "A" else data_dir

        if not os.path.isdir(split_dir):
            logger.warning("Split directory '%s' not found — skipping.", split_dir)
            continue

        # Each subdirectory in split_dir is one class
        class_folders = sorted(
            [
                d
                for d in os.listdir(split_dir)
                if os.path.isdir(os.path.join(split_dir, d))
            ]
        )

        if not class_folders:
            logger.warning("No class sub-folders found in '%s'.", split_dir)
            continue

        all_class_names.update(class_folders)
        split_class_counts[split] = {}

        print(f"\n  Scanning split='{split}' — {len(class_folders)} class folders …")

        for class_name in tqdm(class_folders, desc=f"  [{split}]", ncols=80):
            class_dir = os.path.join(split_dir, class_name)
            class_images = [
                f
                for f in os.listdir(class_dir)
                if os.path.splitext(f)[1].lower() in VALID_EXTENSIONS
            ]

            valid_count = 0
            for fname in class_images:
                fpath = os.path.join(class_dir, fname)
                if _is_valid_image(fpath):
                    records.append(
                        {"image_path": fpath, "label": class_name, "split": split}
                    )
                    valid_count += 1
                else:
                    corrupt_files.append(fpath)
                    logger.warning("Skipping corrupt image: %s", fpath)

            split_class_counts[split][class_name] = valid_count

            if valid_count < 50:
                logger.warning(
                    "Class '%s' (split=%s) has only %d images — "
                    "this may hurt model performance.",
                    class_name,
                    split,
                    valid_count,
                )

    # ── 4. Validate records ───────────────────────────────────────────────────
    if not records:
        raise ValueError(
            "No valid images were found under the dataset directory.\n"
            f"  data_dir = '{data_dir}'\n"
            "  Check that image files exist and have supported extensions "
            f"({', '.join(VALID_EXTENSIONS)})."
        )

    df = pd.DataFrame(records)

    # ── 5. Encode class labels ────────────────────────────────────────────────
    sorted_classes = sorted(all_class_names)

    if len(sorted_classes) < 2:
        raise ValueError(
            f"Only {len(sorted_classes)} class(es) found. "
            "At least 2 classes are required for classification."
        )

    class_to_index = {name: idx for idx, name in enumerate(sorted_classes)}
    df["class_index"] = df["label"].map(class_to_index)

    # ── 6. Print summary ───────────────────────────────────────────────────────
    _print_summary(df, sorted_classes, split_class_counts, corrupt_files)

    return df


# ─────────────────────────────────────────────────────────────────────────────
def _print_summary(
    df: pd.DataFrame,
    class_names: list,
    split_class_counts: dict,
    corrupt_files: list,
) -> None:
    """Prints a formatted summary of the loaded dataset."""
    total = len(df)
    num_classes = len(class_names)

    print(f"\n{'─' * 60}")
    print(f"  DATASET SUMMARY")
    print(f"{'─' * 60}")
    print(f"  Total valid images : {total:,}")
    print(f"  Number of classes  : {num_classes}")
    print(f"  Corrupt/skipped    : {len(corrupt_files)}")

    # Per-split breakdown
    for split, counts in split_class_counts.items():
        split_total = sum(counts.values())
        print(f"\n  [{split.upper()}] — {split_total:,} images across {len(counts)} classes")

    # Per-class table
    print(f"\n  {'Class Name':<55} {'Count':>6}  {'%':>5}")
    print(f"  {'─' * 55}  {'─' * 6}  {'─' * 5}")
    for cls in class_names:
        cls_count = (df["label"] == cls).sum()
        pct = 100.0 * cls_count / total
        print(f"  {cls:<55} {cls_count:>6,}  {pct:>4.1f}%")

    print(f"\n  {'TOTAL':<55} {total:>6,}  100.0%")
    print(f"{'─' * 60}\n")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    # Quick test: pass dataset root as command-line argument
    # Example: python src/data_loading.py ../PlantVillage
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "../PlantVillage"
    try:
        df = load_dataset(data_dir, splits=["train", "valid"])
        print(f"DataFrame shape: {df.shape}")
        print(df.head())
    except (FileNotFoundError, ValueError) as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
