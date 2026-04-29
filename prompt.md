# 🌿 Crop Disease Detection from Leaf Images — Complete Agent Prompt

> **Project Type:** Image Classification using CNN / Transfer Learning  
> **Level:** Undergraduate Semester Project  
> **Goal:** End-to-end ML pipeline — from raw dataset to working prediction demo  
> **Primary Framework:** TensorFlow / Keras (Python)

---

## 📌 Overview

You are building a **complete, reproducible, and well-documented semester project** for detecting crop diseases from leaf images using Convolutional Neural Networks (CNN) and Transfer Learning.

The project must:
1. Load a labeled leaf-image dataset from disk
2. Perform thorough Exploratory Data Analysis (EDA)
3. Preprocess and augment images for training
4. Train a classification model using transfer learning
5. Evaluate with proper metrics
6. Provide a simple, working prediction demo
7. Generate all required output files, reports, and plots
8. Include a `requirements.txt` listing all dependencies

Every step must be **clearly commented**, **modular**, and **reproducible** so a student can run it end-to-end without errors.

---

## ⚠️ Critical Rules for the Agent

- **Do NOT** implement object detection, clustering, RNNs, YOLO, Transformers, or anomaly detection unless explicitly asked later.
- **Do NOT** skip error handling — every file I/O operation must use try/except.
- **Do NOT** hard-code absolute paths — use `os.path.join()` and relative paths everywhere.
- **Do NOT** mix training and test data at any stage.
- **Always** set a random seed (`SEED = 42`) at the top of every script/notebook for reproducibility.
- **Always** save models, plots, and reports to the correct output directories.
- **Always** print progress messages so the user knows what step is running.
- **Always** validate that the dataset loaded correctly before moving to the next step.
- If a step fails, print a **clear, descriptive error message** — never crash silently.

---

## 📁 Required Directory Structure

Create this exact structure at the start of the project. All scripts must use it.

```
crop_disease_detection/
│
├── data/
│   ├── raw/                        # Original downloaded dataset (untouched)
│   └── processed/                  # Resized / cleaned images if saved to disk
│
├── notebooks/
│   └── crop_disease_detection.ipynb  # Main Jupyter notebook (all-in-one)
│
├── src/
│   ├── __init__.py
│   ├── data_loading.py             # Dataset discovery and loading
│   ├── preprocessing.py            # Resize, normalize, encode labels, split
│   ├── augmentation.py             # Augmentation pipeline (training only)
│   ├── eda.py                      # All EDA plots and summaries
│   ├── model.py                    # Model architecture definition
│   ├── train.py                    # Training loop with callbacks
│   ├── evaluate.py                 # Metrics, confusion matrix, report
│   └── predict.py                  # Single-image prediction function
│
├── models/
│   ├── best_model.keras            # Best checkpoint saved during training
│   └── final_model.keras          # Final model after training completes
│
├── reports/
│   ├── figures/
│   │   ├── class_distribution.png
│   │   ├── sample_images_grid.png
│   │   ├── augmented_samples.png
│   │   ├── training_accuracy.png
│   │   ├── training_loss.png
│   │   └── confusion_matrix.png
│   └── classification_report.txt
│
├── app/
│   └── streamlit_app.py            # Optional Streamlit prediction UI
│
├── outputs/
│   └── predictions_sample.png      # Visual output of sample predictions
│
├── requirements.txt                # All Python dependencies with versions
└── README.md                       # Full project documentation
```

---

## 📦 Task 0 — Requirements File

**Create `requirements.txt` in the project root with exact library versions.**

```txt
# Core ML / DL
tensorflow>=2.12.0
keras>=2.12.0

# Data handling
numpy>=1.23.0
pandas>=1.5.0

# Image processing
Pillow>=9.4.0
opencv-python>=4.7.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# ML utilities
scikit-learn>=1.2.0

# Progress bars
tqdm>=4.65.0

# Notebook support
jupyter>=1.0.0
ipykernel>=6.22.0

# Optional UI
streamlit>=1.22.0

# Optional: Gradio (alternative UI)
# gradio>=3.30.0
```

> **Agent instruction:** At the very start of the notebook or main script, check that all required packages are importable. If any are missing, print which ones are missing and exit with a helpful message. Do not crash with an unhandled ImportError.

---

## 🗂️ Task 1 — Dataset Description & Loading

### Dataset Choice

Use one of the following labeled plant-disease datasets with folder-per-class structure:

| Dataset | Source | Notes |
|---|---|---|
| **PlantVillage** | Kaggle / official | ~54,000 images, 38 classes |
| **New Plant Diseases Dataset** | Kaggle | Subset of PlantVillage, pre-split |
| Any similar dataset | Kaggle | Must have class folders |

**Preferred:** [New Plant Diseases Dataset on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)

### Expected Folder Structure of Dataset

```
dataset/
  train/
    Apple___Apple_scab/
    Apple___Black_rot/
    Apple___healthy/
    Corn___healthy/
    Tomato___Late_blight/
    ... (one folder per class)
  valid/
    Apple___Apple_scab/
    ...
  test/         # Optional — create from valid if missing
    ...
```

If the dataset has only one root folder with class subfolders and no train/valid/test split, the code must split it automatically (70% train / 15% validation / 15% test).

### What `data_loading.py` Must Do

```python
# data_loading.py responsibilities:
# 1. Accept a root dataset path as argument
# 2. Walk the directory and detect class names from folder names
# 3. Count the number of valid images per class
# 4. Check every image can be opened (skip and log corrupt files)
# 5. Return a DataFrame with columns: [image_path, label, split]
# 6. Print a clean summary: total images, num classes, class names
# 7. Warn if any class has fewer than 50 images
```

The function signature must be:

```python
def load_dataset(data_dir: str, splits: list = ['train', 'valid']) -> pd.DataFrame:
    """
    Loads image paths and labels from a directory with class subfolders.
    
    Args:
        data_dir: Root path to the dataset.
        splits: List of split folder names to look for.
    
    Returns:
        DataFrame with columns: image_path, label, class_index, split
    """
```

**Error handling required:**
- If `data_dir` does not exist → raise FileNotFoundError with a clear message
- If no images are found → raise ValueError
- If a file cannot be opened with PIL → log the path and skip it
- If fewer than 2 classes are found → raise ValueError

---

## 🔧 Task 2 — Preprocessing

### What `preprocessing.py` Must Do

```python
# preprocessing.py responsibilities:
# 1. Load images from paths in the DataFrame
# 2. Resize all images to a target size
# 3. Convert to RGB (drop alpha channels)
# 4. Normalize pixel values from [0, 255] to [0.0, 1.0]
# 5. One-hot encode labels for categorical_crossentropy
# 6. Return numpy arrays: X_train, X_val, X_test, y_train, y_val, y_test
# 7. Save class_names list for use during prediction
```

**Configuration constants (define at top of file or config section):**

```python
IMAGE_SIZE = (224, 224)   # Use 224x224 for transfer learning, 128x128 for speed
BATCH_SIZE = 32
NUM_CHANNELS = 3          # RGB
SEED = 42
```

**Label encoding:**
- Use `sklearn.preprocessing.LabelEncoder` to encode class names to integers
- Then `keras.utils.to_categorical` to one-hot encode
- Save `class_names` list as a JSON file: `outputs/class_names.json`

**Class imbalance check:**
- After loading, compute the class distribution
- If any class has more than 3× the samples of another class, print a warning
- Optionally apply `class_weight` computation using `sklearn.utils.class_weight.compute_class_weight` for use during training

**If doing an in-memory pipeline (not saving processed images to disk):**
- Use `tf.data.Dataset` or Keras `ImageDataGenerator` for efficiency
- Prefer `tf.data` pipeline for large datasets

---

## 🔀 Task 3 — Data Augmentation

Augmentation must be applied **only to training data**. Validation and test data must NOT be augmented.

### Augmentation to Implement

```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    vertical_flip=False,        # Not natural for leaves — keep False
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)
```

OR using `tf.keras.layers` augmentation (modern approach, preferred):

```python
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
    tf.keras.layers.RandomBrightness(0.1),
])
```

**Agent instruction:** Use the `tf.keras.layers` approach if using TF 2.x, as it is integrated into the model graph and faster. If using `ImageDataGenerator`, keep it consistent throughout.

Save a **grid of augmented sample images** to `reports/figures/augmented_samples.png` to visually verify augmentation is working correctly.

---

## 📊 Task 4 — Exploratory Data Analysis (EDA)

All plots must be saved to `reports/figures/`. Do not just display — always save them with `plt.savefig()`.

### Required EDA Outputs

#### 4.1 — Class Distribution Bar Chart
- X-axis: class names (rotated 45° for readability)
- Y-axis: image count
- Add count labels on top of each bar
- Highlight if any class has significantly fewer samples (imbalance)
- Save as: `reports/figures/class_distribution.png`

#### 4.2 — Sample Image Grid
- Show 5×5 or 4×5 grid of random images from the dataset
- Title each image with its class name
- Use `matplotlib.pyplot.subplots`
- Save as: `reports/figures/sample_images_grid.png`

#### 4.3 — Healthy vs Diseased Samples Side-by-Side
- Pick 3–5 crop types
- Show one healthy and one diseased sample per crop
- Label clearly
- Save as: `reports/figures/healthy_vs_diseased.png`

#### 4.4 — Image Shape / Size Analysis
- Check if all images are the same size before resizing
- Print a summary: min size, max size, most common size
- This confirms whether resizing is needed (it always is)

#### 4.5 — Class Summary Table
- Print a formatted table to console showing:
  - Class name
  - Number of images
  - Percentage of total dataset
  - Split distribution (train/val/test count)

#### 4.6 — Pixel Intensity Distribution (Optional but Recommended)
- Plot histogram of mean pixel values across all training images
- Useful to confirm normalization is needed

---

## 🧠 Task 5 — Model Architecture

### Preferred: Transfer Learning with MobileNetV2

Use MobileNetV2 pretrained on ImageNet as the feature extractor.

```python
def build_model(num_classes: int, input_shape: tuple = (224, 224, 3), 
                fine_tune: bool = False) -> tf.keras.Model:
    """
    Builds a transfer learning model using MobileNetV2.
    
    Args:
        num_classes: Number of output classes.
        input_shape: Shape of input images.
        fine_tune: If True, unfreeze top layers of base model.
    
    Returns:
        Compiled Keras model.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze initially

    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model
```

### Alternative Backbones (use if MobileNetV2 underperforms)

| Backbone | Keras Class | Input Size | Notes |
|---|---|---|---|
| MobileNetV2 | `tf.keras.applications.MobileNetV2` | 224×224 | Fast, lightweight |
| EfficientNetB0 | `tf.keras.applications.EfficientNetB0` | 224×224 | Better accuracy |
| ResNet50 | `tf.keras.applications.ResNet50` | 224×224 | Heavier, slower |

### Fine-Tuning Phase (Optional — Phase 2)

After initial training with frozen base, unfreeze the top 30 layers of the base model and retrain with a lower learning rate:

```python
# Fine-tuning
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # Lower LR
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

### Print Model Summary

Always call `model.summary()` and save it to a text file:

```python
with open('reports/model_summary.txt', 'w') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))
```

---

## 🏋️ Task 6 — Training

### Callbacks to Use

```python
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath='models/best_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger('outputs/training_log.csv')
]
```

### Training Configuration

```python
EPOCHS = 20           # Initial training phase
FINE_TUNE_EPOCHS = 10 # Fine-tuning phase (optional)
BATCH_SIZE = 32
```

### After Training

- Save the final model: `model.save('models/final_model.keras')`
- Save training history as CSV: `pd.DataFrame(history.history).to_csv('outputs/training_history.csv')`

### Training History Plots

Generate and save two plots:

**Plot 1 — Accuracy:**
- Train accuracy vs Val accuracy per epoch
- Mark early stopping point if triggered
- Save as: `reports/figures/training_accuracy.png`

**Plot 2 — Loss:**
- Train loss vs Val loss per epoch
- Save as: `reports/figures/training_loss.png`

Both plots must have:
- Proper axis labels
- Legend
- Grid
- Title

---

## 📈 Task 7 — Evaluation

Evaluate using the **test set only** (never the training or validation set).

### Metrics to Compute

```python
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Compute predictions
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

# Compute metrics
accuracy  = accuracy_score(y_true_classes, y_pred_classes)
precision = precision_score(y_true_classes, y_pred_classes, average='weighted')
recall    = recall_score(y_true_classes, y_pred_classes, average='weighted')
f1        = f1_score(y_true_classes, y_pred_classes, average='weighted')
```

Print all metrics in a formatted table.

### Classification Report

```python
report = classification_report(y_true_classes, y_pred_classes, 
                                target_names=class_names)
print(report)
# Save to file
with open('reports/classification_report.txt', 'w') as f:
    f.write(report)
```

### Confusion Matrix

```python
cm = confusion_matrix(y_true_classes, y_pred_classes)

plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('reports/figures/confusion_matrix.png', dpi=150)
```

### Sample Predictions Visualization

- Show a 3×4 or 4×4 grid of test images
- Label each image: True: X | Pred: Y
- Highlight correct predictions in green, incorrect in red
- Save as: `outputs/predictions_sample.png`

### Misclassified Examples

- Find up to 10 misclassified images
- Display them in a grid with true vs predicted labels
- Save as: `reports/figures/misclassified_examples.png`

---

## 🔮 Task 8 — Prediction Demo

### Core Prediction Function (`src/predict.py`)

```python
def predict_image(image_path: str, model_path: str, 
                  class_names: list, image_size: tuple = (224, 224)) -> dict:
    """
    Predicts the disease class for a single leaf image.
    
    Args:
        image_path: Path to the input image.
        model_path: Path to the saved .keras model.
        class_names: List of class name strings.
        image_size: Target resize dimensions.
    
    Returns:
        dict with keys: predicted_class, confidence, all_probabilities
    
    Raises:
        FileNotFoundError: If image or model path does not exist.
        ValueError: If image cannot be loaded or preprocessed.
    """
    # Load model
    model = tf.keras.models.load_model(model_path)
    
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img = img.resize(image_size)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    
    # Predict
    predictions = model.predict(img_array)[0]
    predicted_index = np.argmax(predictions)
    
    return {
        'predicted_class': class_names[predicted_index],
        'confidence': float(predictions[predicted_index]),
        'all_probabilities': {
            class_names[i]: float(predictions[i]) 
            for i in range(len(class_names))
        }
    }
```

The function must:
- Load the model from disk
- Preprocess the image identically to training (same size, normalization)
- Return predicted class name and confidence percentage
- Print a formatted result to the console

### Demo Script (CLI)

At the bottom of `predict.py`, include a demo block:

```python
if __name__ == '__main__':
    result = predict_image(
        image_path='data/raw/test_sample.jpg',
        model_path='models/best_model.keras',
        class_names=json.load(open('outputs/class_names.json'))
    )
    print(f"Predicted: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']*100:.2f}%")
```

---

## 🌐 Task 9 — Optional Streamlit App (`app/streamlit_app.py`)

If time permits, build a simple Streamlit web interface:

```python
import streamlit as st
from PIL import Image
import json
import sys
sys.path.append('..')
from src.predict import predict_image

st.title("🌿 Crop Disease Detection")
st.write("Upload a leaf image to detect disease.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    # Save temporarily and predict
    temp_path = "temp_upload.jpg"
    image.save(temp_path)
    
    class_names = json.load(open('../outputs/class_names.json'))
    result = predict_image(temp_path, '../models/best_model.keras', class_names)
    
    st.success(f"**Predicted Disease:** {result['predicted_class']}")
    st.info(f"**Confidence:** {result['confidence']*100:.2f}%")
    
    # Bar chart of top 5 probabilities
    top5 = sorted(result['all_probabilities'].items(), 
                  key=lambda x: x[1], reverse=True)[:5]
    labels, scores = zip(*top5)
    st.bar_chart(dict(zip(labels, scores)))
```

To run: `streamlit run app/streamlit_app.py`

---

## 📝 Task 10 — README.md

Generate a complete `README.md` with the following sections:

```markdown
# Crop Disease Detection using CNN & Transfer Learning

## Project Overview
## Dataset
## Project Structure
## Installation & Setup
## How to Run
  - Data Loading
  - Training
  - Evaluation
  - Prediction Demo
  - Streamlit App (if built)
## Model Architecture
## Results
  - Accuracy, Precision, Recall, F1
  - Training curves (embed images)
  - Confusion matrix (embed image)
## Technologies Used
## Future Work
## References
```

---

## 📋 Task 11 — Final Report Support

Generate the following text files for the report:

- `reports/model_summary.txt` — Keras model architecture
- `reports/classification_report.txt` — Per-class precision, recall, F1
- `outputs/training_history.csv` — Epoch-wise metrics
- `outputs/training_log.csv` — Callback training log
- `outputs/class_names.json` — Ordered list of class names

---

## ✅ Implementation Priority Checklist

Follow this order strictly. Do not skip to advanced steps before basics work:

```
[ ] 0. Create directory structure and requirements.txt
[ ] 1. Load dataset — verify paths, class names, image count
[ ] 2. Preprocess — resize, normalize, encode labels, split
[ ] 3. EDA — all 4 required plots + class summary table
[ ] 4. Data augmentation — training pipeline only
[ ] 5. Build model — MobileNetV2 + custom head
[ ] 6. Train model — with all callbacks, save best model
[ ] 7. Plot training history — accuracy and loss curves
[ ] 8. Evaluate on test set — all metrics + confusion matrix
[ ] 9. Sample predictions visualization
[ ] 10. Prediction demo function — single image input
[ ] 11. Save all outputs to correct folders
[ ] 12. Generate README.md
[ ] 13. Optional: Streamlit app
[ ] 14. Optional: Fine-tune top layers of base model
```

---

## 🏁 Success Definition

The project is fully complete when **all** of the following are true:

| Checkpoint | Verification |
|---|---|
| Dataset loads without errors | Class names printed, image counts shown |
| Preprocessing works | X_train shape correct, values in [0,1] |
| EDA plots saved | All PNG files exist in `reports/figures/` |
| Model builds | `model.summary()` prints without errors |
| Training completes | `best_model.keras` saved, history CSV exists |
| Evaluation metrics printed | Accuracy, F1, confusion matrix plotted |
| Prediction works | Single image → class name + confidence printed |
| requirements.txt exists | All packages listed with versions |
| README.md exists | Complete documentation |

---

## 🔑 Key Constants Reference

| Variable | Value | Notes |
|---|---|---|
| `SEED` | `42` | Set at top of every file |
| `IMAGE_SIZE` | `(224, 224)` | For transfer learning |
| `BATCH_SIZE` | `32` | Reduce to 16 if OOM error |
| `EPOCHS` | `20` | Adjust with EarlyStopping |
| `LEARNING_RATE` | `1e-3` | Initial; reduced to `1e-5` for fine-tuning |
| `TRAIN_SPLIT` | `0.70` | If splitting manually |
| `VAL_SPLIT` | `0.15` | If splitting manually |
| `TEST_SPLIT` | `0.15` | If splitting manually |
| `DROPOUT_RATE_1` | `0.4` | First dropout layer |
| `DROPOUT_RATE_2` | `0.3` | Second dropout layer |

---

*Generated for semester project submission — ensure all outputs are present before final submission.*
