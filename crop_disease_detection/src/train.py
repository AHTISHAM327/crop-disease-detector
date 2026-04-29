"""
train.py
========
Training pipeline for the Crop Disease Detection project.

Steps:
  1. Build model
  2. Set up callbacks (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger)
  3. Train phase 1 — frozen backbone
  4. (Optional) Train phase 2 — fine-tune top layers
  5. Save final model and training history
  6. Plot accuracy and loss curves

Author: Crop Disease Detection Project
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def build_callbacks(
    checkpoint_path: str = "models/best_model.keras",
    csv_log_path:    str = "outputs/training_log.csv",
    patience_es:     int = 7,
    patience_lr:     int = 3,
    min_lr:          float = 1e-7,
) -> list:
    """
    Creates the standard set of Keras callbacks for training.

    Args:
        checkpoint_path : Path to save the best model checkpoint.
        csv_log_path    : Path for the CSV training log.
        patience_es     : EarlyStopping patience (epochs without improvement).
        patience_lr     : ReduceLROnPlateau patience.
        min_lr          : Minimum learning rate for ReduceLROnPlateau.

    Returns:
        List of tf.keras.callbacks objects.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError("TensorFlow is required.") from e

    os.makedirs(os.path.dirname(checkpoint_path) if os.path.dirname(checkpoint_path) else ".", exist_ok=True)
    os.makedirs(os.path.dirname(csv_log_path) if os.path.dirname(csv_log_path) else ".", exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
            mode="max",
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
            mode="max",
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=min_lr,
            verbose=1,
            mode="min",
        ),
        tf.keras.callbacks.CSVLogger(csv_log_path, append=False),
    ]

    print(f"  Callbacks configured:")
    print(f"    EarlyStopping   patience={patience_es}")
    print(f"    ModelCheckpoint → {checkpoint_path}")
    print(f"    ReduceLROnPlateau patience={patience_lr}, min_lr={min_lr}")
    print(f"    CSVLogger       → {csv_log_path}")

    return callbacks


# ─────────────────────────────────────────────────────────────────────────────
def train_model(
    model:           "tf.keras.Model",
    train_dataset:   "tf.data.Dataset | tuple",
    val_dataset:     "tf.data.Dataset | tuple",
    epochs:          int = 20,
    class_weights:   dict | None = None,
    callbacks:       list | None = None,
    checkpoint_path: str = "models/best_model.keras",
    csv_log_path:    str = "outputs/training_log.csv",
) -> "tf.keras.callbacks.History":
    """
    Runs the primary training loop.

    Args:
        model          : Compiled Keras model.
        train_dataset  : tf.data.Dataset or (X_train, y_train) tuple.
        val_dataset    : tf.data.Dataset or (X_val, y_val) tuple.
        epochs         : Maximum training epochs.
        class_weights  : Optional dict {class_idx: weight} for imbalanced data.
        callbacks      : List of Keras callbacks (built automatically if None).
        checkpoint_path: Where to save the best checkpoint.
        csv_log_path   : Where to save epoch-level CSV log.

    Returns:
        Keras History object.
    """
    if callbacks is None:
        callbacks = build_callbacks(
            checkpoint_path=checkpoint_path,
            csv_log_path=csv_log_path,
        )

    print(f"\n{'=' * 60}")
    print(f"  Training Phase 1 — Frozen Backbone")
    print(f"{'=' * 60}")
    print(f"  Max epochs    : {epochs}")
    print(f"  Class weights : {'Yes' if class_weights else 'No'}")

    # Support both Dataset and raw numpy inputs
    if isinstance(train_dataset, tuple):
        X_train, y_train = train_dataset
        X_val,   y_val   = val_dataset
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )

    # Save training history as CSV
    _save_history(history, path="outputs/training_history.csv")

    print(f"\n  Phase 1 training complete ✓")
    best_val_acc = max(history.history.get("val_accuracy", [0]))
    print(f"  Best val_accuracy: {best_val_acc:.4f}  ({best_val_acc * 100:.2f}%)")

    return history


# ─────────────────────────────────────────────────────────────────────────────
def fine_tune_model(
    model:         "tf.keras.Model",
    train_dataset: "tf.data.Dataset | tuple",
    val_dataset:   "tf.data.Dataset | tuple",
    initial_epoch: int = 0,
    fine_tune_epochs: int = 10,
    class_weights: dict | None = None,
    checkpoint_path: str = "models/best_model_finetuned.keras",
    csv_log_path:    str = "outputs/training_log_finetune.csv",
) -> "tf.keras.callbacks.History":
    """
    Phase-2 fine-tuning with a lower learning rate and unfrozen top layers.

    Call enable_fine_tuning(model) BEFORE calling this function.

    Args:
        model             : Model with fine-tuning already enabled.
        train_dataset     : Training data.
        val_dataset       : Validation data.
        initial_epoch     : Starting epoch number (usually = phase-1 epochs ran).
        fine_tune_epochs  : Additional epochs for fine-tuning.
        class_weights     : Optional class weights dict.
        checkpoint_path   : Path for fine-tuned best model.
        csv_log_path      : CSV log for fine-tuning phase.

    Returns:
        Keras History object for the fine-tuning phase.
    """
    callbacks = build_callbacks(
        checkpoint_path=checkpoint_path,
        csv_log_path=csv_log_path,
        patience_es=5,
    )

    total_epochs = initial_epoch + fine_tune_epochs

    print(f"\n{'=' * 60}")
    print(f"  Training Phase 2 — Fine-Tuning")
    print(f"{'=' * 60}")
    print(f"  Epochs        : {initial_epoch} → {total_epochs}")

    if isinstance(train_dataset, tuple):
        X_train, y_train = train_dataset
        X_val,   y_val   = val_dataset
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=total_epochs,
            initial_epoch=initial_epoch,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
    else:
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=total_epochs,
            initial_epoch=initial_epoch,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )

    _save_history(history, path="outputs/training_history_finetune.csv")

    best_val_acc = max(history.history.get("val_accuracy", [0]))
    print(f"\n  Phase 2 fine-tuning complete ✓")
    print(f"  Best val_accuracy: {best_val_acc:.4f}  ({best_val_acc * 100:.2f}%)")

    return history


# ─────────────────────────────────────────────────────────────────────────────
def _save_history(history: "tf.keras.callbacks.History", path: str = "outputs/training_history.csv") -> None:
    """Saves training history dict to CSV."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    try:
        pd.DataFrame(history.history).to_csv(path, index_label="epoch")
        print(f"  Training history saved → {path}")
    except OSError as e:
        logger.error("Could not save training history: %s", e)


# ─────────────────────────────────────────────────────────────────────────────
def plot_training_history(
    history: "tf.keras.callbacks.History",
    fine_tune_history: "tf.keras.callbacks.History | None" = None,
    save_dir: str = "reports/figures",
) -> None:
    """
    Saves accuracy and loss training curves to PNG files.

    Args:
        history            : History object from phase-1 training.
        fine_tune_history  : Optional history object from phase-2 fine-tuning.
        save_dir           : Output directory for PNG files.
    """
    os.makedirs(save_dir, exist_ok=True)

    # Merge histories if fine-tuning was done
    h = history.history.copy()

    if fine_tune_history is not None:
        for key in h:
            if key in fine_tune_history.history:
                h[key] = h[key] + fine_tune_history.history[key]

    epochs = range(1, len(h["accuracy"]) + 1)

    # ── Accuracy Plot ─────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, h["accuracy"],     label="Train Accuracy",      color="#1f77b4", linewidth=2)
    ax.plot(epochs, h["val_accuracy"], label="Validation Accuracy", color="#ff7f0e", linewidth=2, linestyle="--")

    if fine_tune_history is not None:
        n1 = len(history.history["accuracy"])
        ax.axvline(n1 + 0.5, color="gray", linestyle=":", linewidth=1.5, label="Fine-tune start")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Training vs Validation Accuracy", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()

    acc_path = os.path.join(save_dir, "training_accuracy.png")
    try:
        plt.savefig(acc_path, dpi=150, bbox_inches="tight")
        print(f"  Accuracy curve saved → {acc_path}")
    except OSError as e:
        logger.error("Could not save accuracy plot: %s", e)
    finally:
        plt.close(fig)

    # ── Loss Plot ─────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, h["loss"],     label="Train Loss",      color="#2ca02c", linewidth=2)
    ax.plot(epochs, h["val_loss"], label="Validation Loss", color="#d62728", linewidth=2, linestyle="--")

    if fine_tune_history is not None:
        n1 = len(history.history["loss"])
        ax.axvline(n1 + 0.5, color="gray", linestyle=":", linewidth=1.5, label="Fine-tune start")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training vs Validation Loss", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()

    loss_path = os.path.join(save_dir, "training_loss.png")
    try:
        plt.savefig(loss_path, dpi=150, bbox_inches="tight")
        print(f"  Loss curve saved → {loss_path}")
    except OSError as e:
        logger.error("Could not save loss plot: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
def save_final_model(model: "tf.keras.Model", save_dir: str = "models") -> None:
    """
    Saves the final model to disk in .keras format.

    Args:
        model    : Trained Keras model.
        save_dir : Directory to save into.
    """
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "final_model.keras")
    try:
        model.save(path)
        print(f"  Final model saved → {path}")
    except Exception as e:
        logger.error("Could not save final model: %s", e)
