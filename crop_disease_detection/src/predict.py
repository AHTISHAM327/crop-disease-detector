"""
predict.py
==========
Single-image prediction function for the Crop Disease Detection project.

Usage (CLI):
    python src/predict.py path/to/leaf_image.jpg

Usage (API):
    from src.predict import predict_image
    result = predict_image("leaf.jpg", "models/best_model.keras", class_names)

Author: Crop Disease Detection Project
"""

import os
import sys
import json
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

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

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_IMAGE_SIZE  = (224, 224)
DEFAULT_MODEL_PATH  = os.path.join("models", "best_model.keras")
DEFAULT_CLASS_NAMES = os.path.join("outputs", "class_names.json")


# ─────────────────────────────────────────────────────────────────────────────
def predict_image(
    image_path:  str,
    model_path:  str = DEFAULT_MODEL_PATH,
    class_names: list | None = None,
    image_size:  tuple = DEFAULT_IMAGE_SIZE,
    top_k:       int = 5,
) -> dict:
    """
    Predicts the disease class for a single leaf image.

    Args:
        image_path  : Path to the input image (any PIL-readable format).
        model_path  : Path to the saved .keras model file.
        class_names : Ordered list of class name strings.
                      If None, loads from outputs/class_names.json.
        image_size  : Target (H, W) for resizing — must match training size.
        top_k       : Number of top predictions to return.

    Returns:
        dict with keys:
            predicted_class   (str)   – Top-1 class name
            confidence        (float) – Top-1 confidence in [0, 1]
            top_k_predictions (list)  – List of (class_name, probability) tuples
            all_probabilities (dict)  – {class_name: probability} for all classes

    Raises:
        FileNotFoundError : If image_path or model_path does not exist.
        ValueError        : If the image cannot be loaded or preprocessed.
    """

    # ── 1. Validate paths ─────────────────────────────────────────────────────
    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Image file not found: '{image_path}'\n"
            "Please provide the correct path to a leaf image."
        )

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model file not found: '{model_path}'\n"
            "Make sure you have trained the model first (run train.py)."
        )

    # ── 2. Load class names ────────────────────────────────────────────────────
    if class_names is None:
        if not os.path.isfile(DEFAULT_CLASS_NAMES):
            raise FileNotFoundError(
                f"class_names.json not found at '{DEFAULT_CLASS_NAMES}'.\n"
                "Run preprocessing to generate this file."
            )
        try:
            with open(DEFAULT_CLASS_NAMES, "r") as f:
                class_names = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            raise ValueError(f"Could not read class_names.json: {e}") from e

    # ── 3. Load model ─────────────────────────────────────────────────────────
    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError("TensorFlow is required for inference.") from e

    try:
        model = tf.keras.models.load_model(model_path)
        logger.info("Model loaded from '%s'", model_path)
    except Exception as e:
        raise ValueError(f"Failed to load model from '{model_path}': {e}") from e

    # ── 4. Load and preprocess image ──────────────────────────────────────────
    try:
        img = Image.open(image_path).convert("RGB")
        img = img.resize((image_size[1], image_size[0]))  # PIL: (W, H)
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)    # (1, H, W, 3)
    except Exception as e:
        raise ValueError(f"Failed to preprocess image '{image_path}': {e}") from e

    # ── 5. Predict ────────────────────────────────────────────────────────────
    try:
        predictions = model.predict(img_array, verbose=0)[0]
    except Exception as e:
        raise ValueError(f"Model prediction failed: {e}") from e

    predicted_index = int(np.argmax(predictions))
    confidence      = float(predictions[predicted_index])

    # Top-K predictions
    top_k_indices = np.argsort(predictions)[::-1][:top_k]
    top_k_preds   = [(class_names[i], float(predictions[i])) for i in top_k_indices]

    result = {
        "predicted_class":   class_names[predicted_index],
        "confidence":         confidence,
        "top_k_predictions":  top_k_preds,
        "all_probabilities":  {
            class_names[i]: float(predictions[i]) for i in range(len(class_names))
        },
    }

    return result


# ─────────────────────────────────────────────────────────────────────────────
def print_prediction(result: dict) -> None:
    """Prints a formatted prediction result to console."""
    print(f"\n{'=' * 50}")
    print("  🌿 Crop Disease Detection — Prediction Result")
    print(f"{'=' * 50}")
    print(f"  Predicted class : {result['predicted_class']}")
    print(f"  Confidence      : {result['confidence'] * 100:.2f}%")
    print(f"\n  Top-{len(result['top_k_predictions'])} predictions:")
    for rank, (cls, prob) in enumerate(result["top_k_predictions"], 1):
        bar = "█" * int(prob * 30)
        print(f"    {rank}. {cls:<45} {prob * 100:5.2f}%  {bar}")
    print(f"{'=' * 50}\n")


# ─────────────────────────────────────────────────────────────────────────────
def save_prediction_visualization(
    image_path: str,
    result:     dict,
    save_path:  str = "outputs/single_prediction.png",
) -> None:
    """
    Saves a figure showing the image + top-5 prediction bar chart.

    Args:
        image_path : Path to the original input image.
        result     : Output dict from predict_image().
        save_path  : Where to save the output PNG.
    """
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)

    top5      = result["top_k_predictions"][:5]
    labels    = [t[0].split("___")[-1].replace("_", " ") if "___" in t[0] else t[0] for t in top5]
    scores    = [t[1] for t in top5]
    pred_name = result["predicted_class"].split("___")[-1].replace("_", " ") if "___" in result["predicted_class"] else result["predicted_class"]

    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: original image
    try:
        img = Image.open(image_path).convert("RGB")
        ax_img.imshow(img)
    except Exception:
        ax_img.set_facecolor("#cccccc")
        ax_img.text(0.5, 0.5, "Image\nnot found", ha="center", va="center", transform=ax_img.transAxes)

    ax_img.set_title(
        f"Prediction: {pred_name}\nConfidence: {result['confidence'] * 100:.1f}%",
        fontsize=12, fontweight="bold", color="#2c3e50"
    )
    ax_img.axis("off")

    # Right: bar chart
    colors = ["#27ae60" if i == 0 else "#95a5a6" for i in range(len(scores))]
    bars   = ax_bar.barh(range(len(labels)), scores, color=colors, edgecolor="white")
    ax_bar.set_yticks(range(len(labels)))
    ax_bar.set_yticklabels(labels, fontsize=9)
    ax_bar.set_xlabel("Confidence", fontsize=11)
    ax_bar.set_title("Top-5 Predictions", fontsize=12, fontweight="bold")
    ax_bar.set_xlim(0, 1.05)
    ax_bar.invert_yaxis()
    ax_bar.xaxis.grid(True, linestyle="--", alpha=0.6)

    for bar, score in zip(bars, scores):
        ax_bar.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{score * 100:.1f}%",
            va="center", fontsize=9
        )

    plt.suptitle("Crop Disease Detection", fontsize=14, fontweight="bold")
    plt.tight_layout()

    try:
        plt.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"  Prediction visualisation saved → {save_path}")
    except OSError as e:
        logger.error("Could not save prediction visualisation: %s", e)
    finally:
        plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    """
    CLI usage:
        python src/predict.py path/to/leaf_image.jpg
        python src/predict.py path/to/leaf_image.jpg models/best_model.keras
    """
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path> [model_path]")
        print("Example: python src/predict.py data/raw/test_leaf.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL_PATH

    # Load class names from JSON
    try:
        with open(DEFAULT_CLASS_NAMES, "r") as f:
            class_names = json.load(f)
    except FileNotFoundError:
        print(f"[ERROR] class_names.json not found at '{DEFAULT_CLASS_NAMES}'")
        print("  Run the preprocessing pipeline first.")
        sys.exit(1)

    # Run prediction
    try:
        result = predict_image(
            image_path=image_path,
            model_path=model_path,
            class_names=class_names,
        )
        print_prediction(result)
        save_prediction_visualization(image_path, result)

    except FileNotFoundError as e:
        print(f"\n[ERROR — File Not Found]\n  {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"\n[ERROR — Prediction Failed]\n  {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR — Unexpected]\n  {type(e).__name__}: {e}")
        sys.exit(1)
