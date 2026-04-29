# Crop Disease Detection using CNN & Transfer Learning

## Project Overview
End-to-end deep learning pipeline to detect **38 plant disease classes** from leaf images using MobileNetV2 transfer learning on the PlantVillage dataset.

**Pipeline:** Data Loading → EDA → Preprocessing → Augmentation → Training → Evaluation → Prediction Demo

---

## Dataset
- **Source:** [New Plant Diseases Dataset — Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- **Classes:** 38 (disease + healthy combinations across 14 crop types)
- **Train images:** ~43,444 | **Val images:** ~10,861
- **Format:** Folder-per-class (PlantVillage structure)

---

## Project Structure
```
crop_disease_detection/
├── data/raw/                    # Original dataset (symlink/copy PlantVillage here)
├── data/processed/              # Preprocessed images (if saved to disk)
├── notebooks/
│   └── crop_disease_detection.ipynb   # Main all-in-one notebook
├── src/
│   ├── data_loading.py          # Dataset discovery & validation
│   ├── preprocessing.py         # Resize, normalise, split, label encode
│   ├── augmentation.py          # Training-only augmentation pipeline
│   ├── eda.py                   # All EDA plots & summaries
│   ├── model.py                 # MobileNetV2 model architecture
│   ├── train.py                 # Training loop + callbacks + plots
│   ├── evaluate.py              # Metrics, confusion matrix, sample preds
│   ├── predict.py               # Single-image inference
│   └── utils.py                 # Seeds, GPU check, dependency check
├── models/
│   ├── best_model.keras         # Best checkpoint (saved by ModelCheckpoint)
│   └── final_model.keras        # Final model after training
├── reports/
│   ├── figures/                 # All PNG plots
│   ├── classification_report.txt
│   └── model_summary.txt
├── app/
│   └── streamlit_app.py         # Optional web UI
├── outputs/
│   ├── class_names.json
│   ├── training_history.csv
│   ├── training_log.csv
│   └── predictions_sample.png
├── config.yaml                  # All hyperparameters
└── requirements.txt
```

---

## Installation & Setup

### 1. Clone / download the project
```bash
cd crop_disease_detection
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Dataset setup
Place the PlantVillage dataset so the structure looks like:
```
../PlantVillage/
  train/
    Apple___Apple_scab/
    ...
  val/
    Apple___Apple_scab/
    ...
```
Or update `dataset.root_dir` in `config.yaml`.

---

## How to Run

### Option A — Jupyter Notebook (recommended)
```bash
jupyter notebook notebooks/crop_disease_detection.ipynb
```
Run all cells in order. The notebook covers all steps end-to-end.

### Option B — Individual Scripts

**Step 1: Verify dependencies**
```bash
python -c "from src.utils import check_dependencies; check_dependencies()"
```

**Step 2: Run prediction on a new image (after training)**
```bash
python src/predict.py path/to/leaf_image.jpg
python src/predict.py path/to/leaf_image.jpg models/best_model.keras
```

**Step 3: Launch Streamlit web UI**
```bash
streamlit run app/streamlit_app.py
```

---

## Model Architecture

| Layer | Details |
|---|---|
| Input | 224×224×3 (RGB, normalised) |
| Base | MobileNetV2 (ImageNet weights, frozen) |
| GlobalAvgPool2D | Feature aggregation |
| BatchNormalization | Stabilise training |
| Dense(256, ReLU) + Dropout(0.4) | First classification block |
| Dense(128, ReLU) + Dropout(0.3) | Second classification block |
| Dense(38, Softmax) | Output — 38 disease classes |

**Optimizer:** Adam (lr=1e-3 → 1e-5 fine-tune)  
**Loss:** Categorical Cross-Entropy  
**Callbacks:** EarlyStopping · ModelCheckpoint · ReduceLROnPlateau · CSVLogger

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | _After training_ |
| Precision (weighted) | _After training_ |
| Recall (weighted) | _After training_ |
| F1-Score (weighted) | _After training_ |

Training curves, confusion matrix, and sample predictions are saved in `reports/figures/` and `outputs/`.

---

## Technologies Used

| Library | Version | Purpose |
|---|---|---|
| TensorFlow/Keras | ≥2.12 | Model training & inference |
| NumPy | ≥1.23 | Array operations |
| Pandas | ≥1.5 | Data management |
| Pillow | ≥9.4 | Image I/O |
| OpenCV | ≥4.7 | Image utilities |
| Matplotlib | ≥3.7 | Plotting |
| Seaborn | ≥0.12 | Statistical visualisation |
| scikit-learn | ≥1.2 | Metrics & label encoding |
| Streamlit | ≥1.22 | Web prediction UI |

---

## Future Work
- Fine-tune EfficientNetB1/B4 for higher accuracy
- Export model to TFLite for mobile deployment
- Add Grad-CAM visualisation for explainability
- Build a REST API with FastAPI

---

## References
- [PlantVillage Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)
- [TensorFlow Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
