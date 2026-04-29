"""
evaluate.py
===========
Model evaluation for the Crop Disease Detection project.

Computes:
  - Accuracy, Precision, Recall, F1-score (weighted)
  - Per-class classification report
  - Confusion matrix heatmap
  - Sample predictions grid (green = correct, red = incorrect)
  - Misclassified examples grid

All artefacts are saved to the correct output directories.

Author: Crop Disease Detection Project
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

SEED = 42
np.random.seed(SEED)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def evaluate_model(
    model:        "tf.keras.Model",
    X_test:       np.ndarray,
    y_test:       np.ndarray,
    class_names:  list,
    save_dir:     str = "reports",
    figures_dir:  str = "reports/figures",
    outputs_dir:  str = "outputs",
    batch_size:   int = 32,
) -> dict:
    """
    Full evaluation pipeline on the held-out test set.

    Args:
        model       : Trained Keras model.
        X_test      : Float32 test images (N, H, W, 3) in [0, 1].
        y_test      : One-hot test labels (N, num_classes).
        class_names : Ordered list of class name strings.
        save_dir    : Root reports directory.
        figures_dir : Where to save PNG figures.
        outputs_dir : Where to save text reports.
        batch_size  : Batch size for model.predict().

    Returns:
        Dictionary with keys: accuracy, precision, recall, f1, report_text.
    """
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print("  Model Evaluation on Test Set")
    print(f"{'=' * 60}")
    print(f"  Test samples   : {len(X_test):,}")
    print(f"  Classes        : {len(class_names)}")

    # ── Step 1: Predict ───────────────────────────────────────────────────────
    print("\n  Running model.predict() …")
    try:
        y_pred_probs  = model.predict(X_test, batch_size=batch_size, verbose=1)
    except Exception as e:
        raise RuntimeError(f"model.predict() failed: {e}") from e

    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_test,       axis=1)

    # ── Step 2: Compute metrics ───────────────────────────────────────────────
    accuracy  = accuracy_score(y_true_classes, y_pred_classes)
    precision = precision_score(y_true_classes, y_pred_classes, average="weighted", zero_division=0)
    recall    = recall_score(y_true_classes, y_pred_classes, average="weighted", zero_division=0)
    f1        = f1_score(y_true_classes, y_pred_classes, average="weighted", zero_division=0)

    print(f"\n  ┌{'─' * 40}┐")
    print(f"  │ {'METRIC':<20} {'VALUE':>15}     │")
    print(f"  ├{'─' * 40}┤")
    print(f"  │ {'Accuracy':<20} {accuracy:>14.4f}     │")
    print(f"  │ {'Precision (weighted)':<20} {precision:>14.4f}     │")
    print(f"  │ {'Recall (weighted)':<20} {recall:>14.4f}     │")
    print(f"  │ {'F1-Score (weighted)':<20} {f1:>14.4f}     │")
    print(f"  └{'─' * 40}┘")

    if accuracy >= 0.90:
        print(f"\n  ✅ Target accuracy ≥ 90% ACHIEVED ({accuracy * 100:.2f}%)")
    else:
        print(f"\n  ⚠️  Accuracy {accuracy * 100:.2f}% < 90% target. Consider more epochs or fine-tuning.")

    # ── Step 3: Classification report ────────────────────────────────────────
    short_names = [n.split("___")[-1].replace("_", " ") if "___" in n else n for n in class_names]
    report_text = classification_report(
        y_true_classes, y_pred_classes,
        target_names=short_names,
        zero_division=0,
    )

    print("\n  Classification Report:\n")
    print(report_text)

    report_path = os.path.join(save_dir, "classification_report.txt")
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("Crop Disease Detection — Classification Report\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Accuracy  : {accuracy:.4f}  ({accuracy * 100:.2f}%)\n")
            f.write(f"Precision : {precision:.4f}\n")
            f.write(f"Recall    : {recall:.4f}\n")
            f.write(f"F1-Score  : {f1:.4f}\n\n")
            f.write(report_text)
        print(f"  Classification report saved → {report_path}")
    except OSError as e:
        logger.error("Could not save classification report: %s", e)

    # ── Step 4: Confusion matrix ──────────────────────────────────────────────
    _plot_confusion_matrix(y_true_classes, y_pred_classes, short_names, figures_dir)

    # ── Step 5: Sample predictions grid ──────────────────────────────────────
    _plot_sample_predictions(
        X_test, y_true_classes, y_pred_classes, y_pred_probs,
        class_names, outputs_dir
    )

    # ── Step 6: Misclassified examples ────────────────────────────────────────
    _plot_misclassified(
        X_test, y_true_classes, y_pred_classes, y_pred_probs,
        class_names, figures_dir
    )

    print(f"\n  Evaluation complete ✓\n")

    return {
        "accuracy":  accuracy,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "report_text": report_text,
    }


# ─────────────────────────────────────────────────────────────────────────────
def _plot_confusion_matrix(
    y_true:     np.ndarray,
    y_pred:     np.ndarray,
    class_names: list,
    figures_dir: str,
) -> None:
    """Plots and saves a seaborn confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    n  = len(class_names)

    # If too many classes (>20), use a smaller font and hide annotation numbers
    annot  = n <= 20
    annot_kws = {"size": 7} if annot else {}
    fmt    = "d" if annot else ""

    fig_size = max(14, n * 0.55)
    fig, ax  = plt.subplots(figsize=(fig_size, fig_size * 0.9))

    sns.heatmap(
        cm,
        annot=annot,
        fmt=fmt,
        annot_kws=annot_kws,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.3,
        ax=ax,
    )

    ax.set_title("Confusion Matrix — Test Set", fontsize=15, fontweight="bold", pad=16)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    plt.tight_layout()

    save_path = os.path.join(figures_dir, "confusion_matrix.png")
    try:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Confusion matrix saved → {save_path}")
    except OSError as e:
        logger.error("Could not save confusion matrix: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def _plot_sample_predictions(
    X_test:         np.ndarray,
    y_true_classes: np.ndarray,
    y_pred_classes: np.ndarray,
    y_pred_probs:   np.ndarray,
    class_names:    list,
    outputs_dir:    str,
    n_rows:         int = 4,
    n_cols:         int = 4,
) -> None:
    """
    Grid of sample test images with True/Predicted labels.
    Green border = correct, Red border = incorrect.
    """
    rng     = np.random.default_rng(SEED)
    indices = rng.choice(len(X_test), size=n_rows * n_cols, replace=False)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3.3))
    axes = axes.flatten()

    for ax, idx in zip(axes, indices):
        img        = X_test[idx]
        true_cls   = y_true_classes[idx]
        pred_cls   = y_pred_classes[idx]
        confidence = y_pred_probs[idx][pred_cls]
        correct    = true_cls == pred_cls

        true_name  = class_names[true_cls].split("___")[-1].replace("_", " ") if "___" in class_names[true_cls] else class_names[true_cls]
        pred_name  = class_names[pred_cls].split("___")[-1].replace("_", " ") if "___" in class_names[pred_cls] else class_names[pred_cls]

        ax.imshow(np.clip(img, 0, 1))

        color = "#2ecc71" if correct else "#e74c3c"
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(4)

        ax.set_title(
            f"True: {true_name}\nPred: {pred_name}\n({confidence * 100:.1f}%)",
            fontsize=7,
            color=color,
            fontweight="bold",
            pad=3,
        )
        ax.axis("off")

    fig.suptitle(
        "Sample Predictions — Test Set\n(Green = Correct, Red = Incorrect)",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout()

    save_path = os.path.join(outputs_dir, "predictions_sample.png")
    try:
        plt.savefig(save_path, dpi=140, bbox_inches="tight")
        print(f"  Sample predictions saved → {save_path}")
    except OSError as e:
        logger.error("Could not save sample predictions: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def _plot_misclassified(
    X_test:         np.ndarray,
    y_true_classes: np.ndarray,
    y_pred_classes: np.ndarray,
    y_pred_probs:   np.ndarray,
    class_names:    list,
    figures_dir:    str,
    max_n:          int = 12,
) -> None:
    """Plots up to max_n misclassified examples."""
    misclassified_idx = np.where(y_true_classes != y_pred_classes)[0]

    if len(misclassified_idx) == 0:
        print("  No misclassified examples found (perfect test accuracy).")
        return

    n_show = min(max_n, len(misclassified_idx))
    rng    = np.random.default_rng(SEED)
    chosen = rng.choice(misclassified_idx, size=n_show, replace=False)

    n_cols = 4
    n_rows = (n_show + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.2, n_rows * 3.5))
    axes = axes.flatten()

    for ax, idx in zip(axes, chosen):
        img        = X_test[idx]
        true_cls   = y_true_classes[idx]
        pred_cls   = y_pred_classes[idx]
        confidence = y_pred_probs[idx][pred_cls]

        true_name = class_names[true_cls].split("___")[-1].replace("_", " ") if "___" in class_names[true_cls] else class_names[true_cls]
        pred_name = class_names[pred_cls].split("___")[-1].replace("_", " ") if "___" in class_names[pred_cls] else class_names[pred_cls]

        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(
            f"True: {true_name}\nPred: {pred_name} ({confidence * 100:.1f}%)",
            fontsize=7, color="#e74c3c", fontweight="bold", pad=2
        )
        ax.axis("off")

    for ax in axes[n_show:]:
        ax.axis("off")

    fig.suptitle(f"Misclassified Examples (n={n_show})", fontsize=13, fontweight="bold")
    plt.tight_layout()

    save_path = os.path.join(figures_dir, "misclassified_examples.png")
    try:
        plt.savefig(save_path, dpi=140, bbox_inches="tight")
        print(f"  Misclassified examples saved → {save_path}")
    except OSError as e:
        logger.error("Could not save misclassified examples: %s", e)
    finally:
        plt.close(fig)
