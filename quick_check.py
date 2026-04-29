import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath('crop_disease_detection')
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from src.data_loading import load_dataset
from src.preprocessing import preprocess_dataset
from src.model import build_model
from src.train import train_model
from src.evaluate import evaluate_model
from src.utils import set_all_seeds

set_all_seeds(42)

print("Loading dataset...")
df = load_dataset("../PlantVillage", splits=['train', 'val'])

# Take a very small subset: 2 images per class per split
print("Subsetting data for a quick test...")
subset_df = df.groupby(['label', 'split']).head(2).reset_index(drop=True)

print(f"Subset size: {len(subset_df)}")

print("Preprocessing...")
result = preprocess_dataset(subset_df, target_size=(64, 64), output_dir="outputs")

X_train, y_train = result['X_train'], result['y_train']
X_val, y_val = result['X_val'], result['y_val']
X_test, y_test = result['X_test'], result['y_test']
class_names = result['class_names']
class_weights = result['class_weights']

print("Building model...")
model = build_model(
    num_classes=len(class_names),
    input_shape=(64, 64, 3),
    learning_rate=1e-3,
    backbone='mobilenetv2'
)

print("Training for 1 epoch...")
history = train_model(
    model,
    train_dataset=(X_train, y_train),
    val_dataset=(X_val, y_val),
    epochs=1,
    class_weights=class_weights,
    checkpoint_path="models/test_model.keras",
    csv_log_path="outputs/test_log.csv"
)

print("Evaluating...")
metrics = evaluate_model(
    model,
    X_test=X_test,
    y_test=y_test,
    class_names=class_names,
    save_dir="reports",
    figures_dir="reports/figures",
    outputs_dir="outputs"
)

print("\nQUICK CHECK FINISHED SUCCESSFULLY!")
