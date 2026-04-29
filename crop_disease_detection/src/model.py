"""
model.py
========
Model architecture definitions for the Crop Disease Detection project.

Provides:
  - build_model()         : MobileNetV2 transfer learning model (primary)
  - build_efficientnet()  : EfficientNetB0 alternative
  - enable_fine_tuning()  : Unfreeze top layers for phase-2 fine-tuning
  - save_model_summary()  : Write model.summary() to a text file

Author: Crop Disease Detection Project
"""

import os
import logging

SEED = 42
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
def build_model(
    num_classes: int,
    input_shape: tuple = (224, 224, 3),
    learning_rate: float = 1e-3,
    dropout_1: float = 0.4,
    dropout_2: float = 0.3,
    fine_tune: bool = False,
    backbone: str = "mobilenetv2",
) -> "tf.keras.Model":
    """
    Builds a transfer learning classification model.

    Architecture:
      Input → [Augmentation] → Base Model (frozen) → GlobalAvgPool →
      BatchNorm → Dense(256, relu) → Dropout → Dense(128, relu) →
      Dropout → Dense(num_classes, softmax)

    Args:
        num_classes   : Number of output disease classes.
        input_shape   : Shape of one input image (H, W, C).
        learning_rate : Initial Adam learning rate.
        dropout_1     : Dropout rate after first Dense layer.
        dropout_2     : Dropout rate after second Dense layer.
        fine_tune     : If True, unfreeze the top 30 layers of the base.
        backbone      : 'mobilenetv2' | 'efficientnetb0' | 'resnet50'

    Returns:
        Compiled tf.keras.Model ready for training.

    Raises:
        ImportError : If TensorFlow is not installed.
        ValueError  : If an unknown backbone name is given.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError(
            "TensorFlow is required. Install with:  pip install tensorflow"
        ) from e

    # ── Select backbone ───────────────────────────────────────────────────────
    backbone = backbone.lower().strip()
    backbone_map = {
        "mobilenetv2":   tf.keras.applications.MobileNetV2,
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "resnet50":       tf.keras.applications.ResNet50,
    }

    if backbone not in backbone_map:
        raise ValueError(
            f"Unknown backbone '{backbone}'. Choose from: {list(backbone_map.keys())}"
        )

    BackboneClass = backbone_map[backbone]

    print(f"\n  Building model with backbone: {backbone.upper()}")
    print(f"    Input shape   : {input_shape}")
    print(f"    Num classes   : {num_classes}")
    print(f"    Fine-tune     : {fine_tune}")
    print(f"    Learning rate : {learning_rate}")

    # ── Base model ────────────────────────────────────────────────────────────
    base_model = BackboneClass(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False   # Freeze the backbone initially

    if fine_tune:
        # Unfreeze top 30 layers for phase-2 fine-tuning
        fine_tune_at = max(0, len(base_model.layers) - 30)
        for layer in base_model.layers:
            layer.trainable = False
        for layer in base_model.layers[fine_tune_at:]:
            layer.trainable = True

        trainable_count = sum(1 for l in base_model.layers if l.trainable)
        print(f"    Fine-tuning   : top {30} layers unfrozen ({trainable_count} trainable layers in base)")

    # ── Classification head ───────────────────────────────────────────────────
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Pass through base model
    x = base_model(inputs, training=False)

    # Global pooling + batch norm
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.BatchNormalization(name="batch_norm")(x)

    # Dense block 1
    x = tf.keras.layers.Dense(256, activation="relu", name="dense_256")(x)
    x = tf.keras.layers.Dropout(dropout_1, seed=SEED, name="dropout_1")(x)

    # Dense block 2
    x = tf.keras.layers.Dense(128, activation="relu", name="dense_128")(x)
    x = tf.keras.layers.Dropout(dropout_2, seed=SEED, name="dropout_2")(x)

    # Output layer
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="output_softmax"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"CropDisease_{backbone}")

    # ── Compile ───────────────────────────────────────────────────────────────
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    print(f"  Model compiled ✓  (total params: {model.count_params():,})\n")
    return model


# ─────────────────────────────────────────────────────────────────────────────
def enable_fine_tuning(
    model: "tf.keras.Model",
    learning_rate: float = 1e-5,
    unfreeze_last_n: int = 30,
) -> "tf.keras.Model":
    """
    Enables fine-tuning by unfreezing the top N layers of the base model.

    Call this AFTER the initial training phase converges.

    Args:
        model           : The compiled Keras model from build_model().
        learning_rate   : Reduced learning rate for fine-tuning (default 1e-5).
        unfreeze_last_n : Number of layers from the end of base to unfreeze.

    Returns:
        Re-compiled model with fine-tuning enabled.
    """
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError("TensorFlow is required.") from e

    # Find the base model layer (first layer that is itself a model)
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        logger.warning("Could not locate base model sub-layer — unfreezing all layers.")
        model.trainable = True
    else:
        base_model.trainable = True
        fine_tune_at = max(0, len(base_model.layers) - unfreeze_last_n)
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        print(f"  Fine-tuning: unfreezing top {unfreeze_last_n} layers of base model.")

    # Re-compile with a much lower learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    print(f"  Model re-compiled for fine-tuning (lr={learning_rate}) ✓")
    return model


# ─────────────────────────────────────────────────────────────────────────────
def save_model_summary(model: "tf.keras.Model", save_path: str = "reports/model_summary.txt") -> None:
    """
    Saves the Keras model summary to a text file.

    Args:
        model     : Compiled Keras model.
        save_path : Destination .txt file.
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    try:
        with open(save_path, "w", encoding="utf-8") as f:
            model.summary(print_fn=lambda x: f.write(x + "\n"))
        print(f"  Model summary saved → {save_path}")
    except OSError as e:
        logger.error("Could not save model summary: %s", e)
