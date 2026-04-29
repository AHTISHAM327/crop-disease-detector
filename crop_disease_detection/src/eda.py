"""
eda.py
======
Exploratory Data Analysis (EDA) for the Crop Disease Detection project.

All plots are saved to reports/figures/.
No plot is shown interactively — only saved to disk.

Author: Crop Disease Detection Project
"""

import os
import random
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from PIL import Image

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# ── Style ────────────────────────────────────────────────────────────────────
FIGURE_DIR = os.path.join("reports", "figures")
sns.set_theme(style="whitegrid", palette="muted")
PALETTE = sns.color_palette("husl", 38)


# ─────────────────────────────────────────────────────────────────────────────
def _ensure_fig_dir(path: str = FIGURE_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    return path


# ─────────────────────────────────────────────────────────────────────────────
def plot_class_distribution(
    df: pd.DataFrame,
    save_path: str | None = None,
    split: str = "train",
) -> None:
    """
    Bar chart of image counts per class.

    Args:
        df        : DataFrame with columns [label, split].
        save_path : Where to save the PNG. Defaults to reports/figures/class_distribution.png.
        split     : Which split to count ('train' | 'val' | 'test' | all).
    """
    _ensure_fig_dir()
    save_path = save_path or os.path.join(FIGURE_DIR, "class_distribution.png")

    subset = df[df["split"] == split] if split in df["split"].unique() else df
    counts = subset["label"].value_counts().sort_values(ascending=False)

    # Shorten class names for readability
    short_names = [n.split("___")[-1] if "___" in n else n for n in counts.index]
    short_names = [n.replace("_", " ") for n in short_names]

    n = len(counts)
    fig, ax = plt.subplots(figsize=(max(14, n * 0.45), 7))

    colors = sns.color_palette("husl", n)
    bars = ax.bar(range(n), counts.values, color=colors, edgecolor="white", linewidth=0.6)

    # Count labels on top of bars
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.values.max() * 0.01,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            rotation=90,
        )

    ax.set_xticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Disease Class", fontsize=12)
    ax.set_ylabel("Image Count", fontsize=12)
    ax.set_title(
        f"Class Distribution — {split.capitalize()} Set\n"
        f"({len(counts)} classes, {counts.sum():,} images total)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )

    # Highlight imbalance: classes with < 50% of mean
    mean_count = counts.mean()
    for i, (bar, count) in enumerate(zip(bars, counts.values)):
        if count < 0.5 * mean_count:
            bar.set_edgecolor("red")
            bar.set_linewidth(2)

    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    plt.tight_layout()

    try:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [EDA] Class distribution chart saved → {save_path}")
    except OSError as e:
        logger.error("Could not save class distribution chart: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def plot_sample_images_grid(
    df: pd.DataFrame,
    save_path: str | None = None,
    n_rows: int = 5,
    n_cols: int = 5,
    split: str = "train",
) -> None:
    """
    5×5 grid of random sample images with class labels.

    Args:
        df       : DataFrame with columns [image_path, label, split].
        save_path: Output PNG path.
        n_rows   : Grid rows.
        n_cols   : Grid columns.
        split    : Which split to sample from.
    """
    _ensure_fig_dir()
    save_path = save_path or os.path.join(FIGURE_DIR, "sample_images_grid.png")

    subset = df[df["split"] == split] if split in df["split"].unique() else df
    samples = subset.sample(n=min(n_rows * n_cols, len(subset)), random_state=SEED)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.8, n_rows * 2.8))
    axes = axes.flatten()

    for ax, (_, row) in zip(axes, samples.iterrows()):
        try:
            img = Image.open(row["image_path"]).convert("RGB")
            ax.imshow(img)
        except Exception:
            ax.set_facecolor("#cccccc")
            ax.text(0.5, 0.5, "Error", ha="center", va="center", transform=ax.transAxes)

        label = row["label"]
        short = label.split("___")[-1].replace("_", " ") if "___" in label else label.replace("_", " ")
        plant = label.split("___")[0].replace("_", " ") if "___" in label else ""
        ax.set_title(f"{plant}\n{short}", fontsize=7, fontweight="bold", pad=2)
        ax.axis("off")

    # Hide unused axes
    for ax in axes[len(samples):]:
        ax.axis("off")

    fig.suptitle("Sample Images from Training Set", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()

    try:
        plt.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"  [EDA] Sample images grid saved → {save_path}")
    except OSError as e:
        logger.error("Could not save sample images grid: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def plot_healthy_vs_diseased(
    df: pd.DataFrame,
    save_path: str | None = None,
    crop_types: list | None = None,
) -> None:
    """
    Side-by-side comparison: healthy vs diseased leaf for several crops.

    Args:
        df          : DataFrame with [image_path, label].
        save_path   : Output PNG path.
        crop_types  : List of crop names (e.g. ['Apple', 'Tomato', 'Corn']).
                      If None, auto-detect from data.
    """
    _ensure_fig_dir()
    save_path = save_path or os.path.join(FIGURE_DIR, "healthy_vs_diseased.png")

    # Auto-detect crops that have both healthy and diseased classes
    all_labels = df["label"].unique()
    plants_with_healthy = {
        lbl.split("___")[0]
        for lbl in all_labels
        if "___healthy" in lbl
    }
    plants_with_disease = {
        lbl.split("___")[0]
        for lbl in all_labels
        if "___healthy" not in lbl and "___" in lbl
    }
    valid_crops = sorted(plants_with_healthy & plants_with_disease)

    if not valid_crops:
        logger.warning("No crops with both healthy and diseased classes found.")
        return

    crops = (crop_types or valid_crops)[:5]  # Show at most 5 crops
    n_crops = len(crops)

    fig, axes = plt.subplots(n_crops, 2, figsize=(8, 3.5 * n_crops))
    if n_crops == 1:
        axes = [axes]

    for row_idx, crop in enumerate(crops):
        healthy_rows = df[df["label"] == f"{crop}___healthy"]
        diseased_rows = df[df["label"].str.startswith(crop) & ~df["label"].str.endswith("healthy")]

        for col_idx, (subset, title_prefix, color) in enumerate(
            [(healthy_rows, "Healthy", "darkgreen"), (diseased_rows, "Diseased", "crimson")]
        ):
            ax = axes[row_idx][col_idx]
            if len(subset) == 0:
                ax.axis("off")
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                continue

            sample_row = subset.sample(1, random_state=SEED).iloc[0]
            try:
                img = Image.open(sample_row["image_path"]).convert("RGB")
                ax.imshow(img)
            except Exception:
                ax.set_facecolor("#eee")

            disease_name = sample_row["label"].split("___")[-1].replace("_", " ")
            ax.set_title(
                f"{crop.replace('_', ' ')} — {title_prefix}\n({disease_name})",
                fontsize=9,
                fontweight="bold",
                color=color,
            )
            ax.axis("off")

    fig.suptitle("Healthy vs Diseased Leaf Samples", fontsize=14, fontweight="bold")
    plt.tight_layout()

    try:
        plt.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"  [EDA] Healthy vs diseased saved → {save_path}")
    except OSError as e:
        logger.error("Could not save healthy_vs_diseased: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def analyse_image_shapes(df: pd.DataFrame, sample_n: int = 500) -> dict:
    """
    Samples up to sample_n images and reports width/height statistics.

    Args:
        df       : DataFrame with [image_path].
        sample_n : Max images to sample for speed.

    Returns:
        dict with keys: min_size, max_size, mode_size, mean_size.
    """
    sample = df.sample(min(sample_n, len(df)), random_state=SEED)
    widths, heights = [], []

    print(f"\n  [EDA] Analysing image shapes (sample of {len(sample)} images) …")
    for _, row in sample.iterrows():
        try:
            with Image.open(row["image_path"]) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception:
            pass

    if not widths:
        logger.warning("No images could be opened for shape analysis.")
        return {}

    sizes = list(zip(widths, heights))
    from collections import Counter
    size_mode = Counter(sizes).most_common(1)[0][0]

    stats = {
        "min_size":  (min(widths), min(heights)),
        "max_size":  (max(widths), max(heights)),
        "mode_size": size_mode,
        "mean_size": (int(np.mean(widths)), int(np.mean(heights))),
    }

    print(f"    Min size  : {stats['min_size']}")
    print(f"    Max size  : {stats['max_size']}")
    print(f"    Mode size : {stats['mode_size']}")
    print(f"    Mean size : {stats['mean_size']}")
    print("    → All images will be resized to (224, 224) for training.")

    return stats


# ─────────────────────────────────────────────────────────────────────────────
def print_class_summary_table(df: pd.DataFrame) -> None:
    """
    Prints a formatted table: class name | count | % | train | val | test counts.

    Args:
        df : DataFrame with columns [label, split].
    """
    total = len(df)
    classes = sorted(df["label"].unique())
    splits = sorted(df["split"].unique())

    header = f"\n  {'Class':<50} {'Total':>7}  {'%':>5}"
    for s in splits:
        header += f"  {s.capitalize():>6}"
    print(header)
    print("  " + "─" * (70 + 8 * len(splits)))

    for cls in classes:
        cls_df = df[df["label"] == cls]
        cnt    = len(cls_df)
        pct    = 100.0 * cnt / total
        short  = cls.split("___")[-1].replace("_", " ") if "___" in cls else cls
        line   = f"  {short:<50} {cnt:>7,}  {pct:>4.1f}%"
        for s in splits:
            sc = (cls_df["split"] == s).sum()
            line += f"  {sc:>6,}"
        print(line)

    print("  " + "─" * (70 + 8 * len(splits)))
    total_line = f"  {'TOTAL':<50} {total:>7,}  100.0%"
    for s in splits:
        sc = (df["split"] == s).sum()
        total_line += f"  {sc:>6,}"
    print(total_line + "\n")


# ─────────────────────────────────────────────────────────────────────────────
def plot_pixel_intensity(
    X_train: np.ndarray,
    save_path: str | None = None,
    sample_n: int = 200,
) -> None:
    """
    Histogram of mean pixel intensity across a sample of training images.

    Args:
        X_train  : Float32 array (N, H, W, 3) in [0, 1].
        save_path: Output PNG path.
        sample_n : How many images to sample for the histogram.
    """
    _ensure_fig_dir()
    save_path = save_path or os.path.join(FIGURE_DIR, "pixel_intensity_distribution.png")

    rng     = np.random.default_rng(SEED)
    indices = rng.choice(len(X_train), size=min(sample_n, len(X_train)), replace=False)
    means   = X_train[indices].mean(axis=(1, 2, 3))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(means, bins=40, color="#4C72B0", edgecolor="white", linewidth=0.5, alpha=0.85)
    ax.axvline(means.mean(), color="crimson", linestyle="--", label=f"Mean = {means.mean():.3f}")
    ax.set_xlabel("Mean Pixel Intensity (normalised)", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.set_title("Pixel Intensity Distribution (Training Set)", fontsize=14, fontweight="bold")
    ax.legend()
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    try:
        plt.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"  [EDA] Pixel intensity distribution saved → {save_path}")
    except OSError as e:
        logger.error("Could not save pixel intensity plot: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def run_full_eda(df: pd.DataFrame, X_train: np.ndarray | None = None) -> None:
    """
    Runs the complete EDA pipeline and saves all plots.

    Args:
        df      : Full DataFrame with [image_path, label, split].
        X_train : Optional preprocessed training images for pixel analysis.
    """
    print(f"\n{'=' * 60}")
    print("  Exploratory Data Analysis (EDA)")
    print(f"{'=' * 60}")

    # 4.1 — Class distribution
    plot_class_distribution(df)

    # 4.2 — Sample image grid
    plot_sample_images_grid(df)

    # 4.3 — Healthy vs diseased
    plot_healthy_vs_diseased(df)

    # 4.4 — Image shape analysis
    analyse_image_shapes(df)

    # 4.5 — Class summary table
    print_class_summary_table(df)

    # 4.6 — Pixel intensity (only if X_train supplied)
    if X_train is not None:
        plot_pixel_intensity(X_train)

    print("  EDA complete ✓\n")
