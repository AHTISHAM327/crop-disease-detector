"""
utils.py
========
Shared utility functions for the Crop Disease Detection project.

Author: Crop Disease Detection Project
"""

import os
import sys
import json
import logging
import random
import numpy as np

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42


# ─────────────────────────────────────────────────────────────────────────────
def set_all_seeds(seed: int = SEED) -> None:
    """
    Sets random seeds for Python, NumPy, and TensorFlow for reproducibility.

    Args:
        seed: Integer seed value (default 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        logging.getLogger(__name__).info("TensorFlow random seed set to %d", seed)
    except ImportError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
def check_gpu() -> None:
    """
    Prints GPU availability information using TensorFlow.
    Enables memory growth to avoid TF consuming all VRAM.
    """
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print(f"  GPU detected: {len(gpus)} device(s)")
            for gpu in gpus:
                print(f"    → {gpu.name}")
            # Enable memory growth so TF doesn't grab all VRAM at once
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError:
                    pass  # Must be set before GPUs are initialized
        else:
            print("  No GPU detected — training will use CPU (slower).")
        print(f"  TensorFlow version : {tf.__version__}")
    except ImportError:
        print("  TensorFlow not installed.")


# ─────────────────────────────────────────────────────────────────────────────
def check_dependencies() -> bool:
    """
    Verifies all required packages are importable.
    Prints which ones are missing and returns False if any are absent.

    Returns:
        True if all dependencies are available, False otherwise.
    """
    required = {
        "tensorflow": "tensorflow>=2.12.0",
        "numpy":      "numpy>=1.23.0",
        "pandas":     "pandas>=1.5.0",
        "PIL":        "Pillow>=9.4.0",
        "cv2":        "opencv-python>=4.7.0",
        "matplotlib": "matplotlib>=3.7.0",
        "seaborn":    "seaborn>=0.12.0",
        "sklearn":    "scikit-learn>=1.2.0",
        "tqdm":       "tqdm>=4.65.0",
    }

    missing = []
    for module, pip_name in required.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(pip_name)

    if missing:
        print("\n[ERROR] Missing required packages:")
        for pkg in missing:
            print(f"  pip install {pkg}")
        print("\nInstall all at once:")
        print("  pip install -r requirements.txt\n")
        return False

    print("  All required packages are available ✓")
    return True


# ─────────────────────────────────────────────────────────────────────────────
def load_class_names(path: str = "outputs/class_names.json") -> list:
    """
    Loads the class names list from a JSON file.

    Args:
        path: Path to class_names.json.

    Returns:
        List of class name strings.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
        ValueError        : If the JSON is malformed.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"class_names.json not found at '{path}'.\n"
            "Run the preprocessing pipeline first to generate it."
        )
    try:
        with open(path, "r", encoding="utf-8") as f:
            names = json.load(f)
        if not isinstance(names, list) or len(names) == 0:
            raise ValueError("class_names.json must contain a non-empty list.")
        return names
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed class_names.json: {e}") from e


# ─────────────────────────────────────────────────────────────────────────────
def create_project_structure(base_dir: str = ".") -> None:
    """
    Creates the full project directory structure if it does not exist.

    Args:
        base_dir: Root directory of the project (default: current directory).
    """
    dirs = [
        "data/raw",
        "data/processed",
        "notebooks",
        "src",
        "models",
        "reports/figures",
        "app",
        "outputs",
    ]

    for d in dirs:
        full = os.path.join(base_dir, d)
        os.makedirs(full, exist_ok=True)

    # Create __init__.py in src/
    init_path = os.path.join(base_dir, "src", "__init__.py")
    if not os.path.exists(init_path):
        open(init_path, "w").close()

    print(f"  Project structure created under '{os.path.abspath(base_dir)}'")


# ─────────────────────────────────────────────────────────────────────────────
def get_config(config_path: str = "config.yaml") -> dict:
    """
    Loads configuration from a YAML file.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Configuration dictionary. Returns {} if file not found (non-fatal).
    """
    if not os.path.isfile(config_path):
        logging.getLogger(__name__).warning(
            "config.yaml not found at '%s' — using defaults.", config_path
        )
        return {}
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        logging.getLogger(__name__).warning("PyYAML not installed — cannot load config.")
        return {}
    except Exception as e:
        logging.getLogger(__name__).error("Error loading config: %s", e)
        return {}


# ─────────────────────────────────────────────────────────────────────────────
def format_seconds(seconds: float) -> str:
    """Converts a duration in seconds to a human-readable string."""
    minutes, secs = divmod(int(seconds), 60)
    hours,   mins = divmod(minutes, 60)
    if hours:
        return f"{hours}h {mins}m {secs}s"
    if mins:
        return f"{mins}m {secs}s"
    return f"{secs}s"
