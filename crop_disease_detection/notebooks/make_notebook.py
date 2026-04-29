"""Script to generate the crop_disease_detection.ipynb notebook."""
import json, os

def code_cell(source):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': source
    }

def md_cell(source):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': source}

cells = []

cells.append(md_cell(
    "# \U0001f33f Crop Disease Detection using CNN & Transfer Learning\n\n"
    "**Semester Project** | TensorFlow / Keras | MobileNetV2 | PlantVillage (38 classes)\n\n---\n\n"
    "### Pipeline\n`Data Loading \u2192 EDA \u2192 Preprocessing \u2192 Augmentation \u2192 Training \u2192 Evaluation \u2192 Prediction Demo`"
))

# Cell 0 — Setup
cells.append(md_cell("## 0. Environment Setup"))
cells.append(code_cell(
    "import os, sys, json, time, warnings\n"
    "warnings.filterwarnings('ignore')\n\n"
    "# Set working directory to project root\n"
    "PROJECT_ROOT = os.path.abspath('..')\n"
    "sys.path.insert(0, PROJECT_ROOT)\n"
    "os.chdir(PROJECT_ROOT)\n"
    "print('Working directory:', os.getcwd())\n\n"
    "from src.utils import set_all_seeds, check_gpu, check_dependencies, get_config\n\n"
    "set_all_seeds(42)\n\n"
    "if not check_dependencies():\n"
    "    raise SystemExit('Install missing packages: pip install -r requirements.txt')\n\n"
    "check_gpu()\n\n"
    "cfg = get_config('config.yaml')\n"
    "print('Config loaded.')"
))

# Cell 1 — Constants
cells.append(md_cell("## 1. Configuration Constants"))
cells.append(code_cell(
    "SEED             = 42\n"
    "IMAGE_SIZE       = (224, 224)\n"
    "BATCH_SIZE       = 32\n"
    "EPOCHS           = 20\n"
    "FINE_TUNE_EPOCHS = 10\n"
    "LEARNING_RATE    = 1e-3\n"
    "FINE_TUNE_LR     = 1e-5\n"
    "BACKBONE         = 'mobilenetv2'\n\n"
    "DATA_DIR    = 'PlantVillage'\n"
    "MODELS_DIR  = 'models'\n"
    "REPORTS_DIR = 'reports'\n"
    "FIGURES_DIR = os.path.join('reports', 'figures')\n"
    "OUTPUTS_DIR = 'outputs'\n\n"
    "for d in [MODELS_DIR, FIGURES_DIR, OUTPUTS_DIR, REPORTS_DIR]:\n"
    "    os.makedirs(d, exist_ok=True)\n\n"
    "print('Directories ready.')\n"
    "print('IMAGE_SIZE :', IMAGE_SIZE)\n"
    "print('BATCH_SIZE :', BATCH_SIZE)\n"
    "print('BACKBONE   :', BACKBONE)"
))

# Cell 2 — Data Loading
cells.append(md_cell(
    "## 2. Dataset Loading\n\n"
    "Walk the PlantVillage directory, validate all images, and build a labelled DataFrame."
))
cells.append(code_cell(
    "from src.data_loading import load_dataset\n\n"
    "try:\n"
    "    df = load_dataset(DATA_DIR, splits=['train', 'valid'])\n"
    "    print('DataFrame shape:', df.shape)\n"
    "    print(df.head(3))\n"
    "    print('Splits:', df['split'].unique().tolist())\n"
    "    print('Classes:', df['label'].nunique())\n"
    "except FileNotFoundError as e:\n"
    "    print('[ERROR]', e)\n"
    "    raise\n"
))

# Cell 3 — EDA
cells.append(md_cell(
    "## 3. Exploratory Data Analysis (EDA)\n\nAll plots saved to `reports/figures/`."
))
cells.append(code_cell(
    "import pandas as pd\n"
    "from src.eda import (\n"
    "    plot_class_distribution, plot_sample_images_grid,\n"
    "    plot_healthy_vs_diseased, analyse_image_shapes, print_class_summary_table,\n"
    ")\n\n"
    "df_eda = df.copy()\n"
    "df_eda['split'] = df_eda['split'].replace({'valid': 'val'})\n\n"
    "plot_class_distribution(df_eda, split='train')\n"
    "plot_sample_images_grid(df_eda, n_rows=5, n_cols=5, split='train')\n"
    "plot_healthy_vs_diseased(df_eda)\n"
    "shape_stats = analyse_image_shapes(df_eda, sample_n=300)\n"
    "print_class_summary_table(df_eda)\n"
    "print('EDA plots saved to:', FIGURES_DIR)"
))

# Cell 4 — Preprocessing
cells.append(md_cell(
    "## 4. Preprocessing\n\nResize \u2192 Normalise \u2192 One-hot encode \u2192 Stratified split\n\n"
    "> \u26a0\ufe0f **Memory note:** 43k images at 224x224x3 float32 \u2248 8 GB RAM. "
    "Reduce `IMAGE_SIZE = (128, 128)` if you get a MemoryError."
))
cells.append(code_cell(
    "from src.preprocessing import preprocess_dataset\n\n"
    "print('Starting preprocessing — may take several minutes...')\n"
    "t0 = time.time()\n\n"
    "result = preprocess_dataset(df, target_size=IMAGE_SIZE, output_dir=OUTPUTS_DIR)\n\n"
    "X_train = result['X_train']; X_val = result['X_val']; X_test = result['X_test']\n"
    "y_train = result['y_train']; y_val = result['y_val']; y_test = result['y_test']\n"
    "class_names   = result['class_names']\n"
    "class_weights = result['class_weights']\n\n"
    "elapsed = time.time() - t0\n"
    "print(f'Preprocessing done in {elapsed/60:.1f} min')\n"
    "print('X_train:', X_train.shape, '  y_train:', y_train.shape)\n"
    "print('X_val  :', X_val.shape,   '  y_val  :', y_val.shape)\n"
    "print('X_test :', X_test.shape,  '  y_test :', y_test.shape)\n"
    "print('Pixel range: [%.3f, %.3f]' % (X_train.min(), X_train.max()))"
))

# Cell 5 — Augmentation
cells.append(md_cell(
    "## 5. Data Augmentation\n\n"
    "Build `tf.data` pipelines. Augmentation applied **only** to the training set."
))
cells.append(code_cell(
    "from src.augmentation import create_tf_dataset, visualise_augmented_samples\n\n"
    "train_ds = create_tf_dataset(X_train, y_train, batch_size=BATCH_SIZE, augment=True,  shuffle=True)\n"
    "val_ds   = create_tf_dataset(X_val,   y_val,   batch_size=BATCH_SIZE, augment=False, shuffle=False)\n"
    "test_ds  = create_tf_dataset(X_test,  y_test,  batch_size=BATCH_SIZE, augment=False, shuffle=False)\n\n"
    "print('Datasets ready.')\n\n"
    "visualise_augmented_samples(\n"
    "    X_train, class_names, y_train,\n"
    "    save_path=os.path.join(FIGURES_DIR, 'augmented_samples.png'),\n"
    "    n_images=4, n_aug=4,\n"
    ")"
))

# Cell 6 — Model
cells.append(md_cell(
    "## 6. Model Architecture\n\nMobileNetV2 (ImageNet) + custom classification head for 38 classes."
))
cells.append(code_cell(
    "from src.model import build_model, save_model_summary\n\n"
    "model = build_model(\n"
    "    num_classes=len(class_names),\n"
    "    input_shape=IMAGE_SIZE + (3,),\n"
    "    learning_rate=LEARNING_RATE,\n"
    "    backbone=BACKBONE,\n"
    ")\n\n"
    "model.summary()\n\n"
    "save_model_summary(model, save_path=os.path.join(REPORTS_DIR, 'model_summary.txt'))"
))

# Cell 7 — Training Phase 1
cells.append(md_cell(
    "## 7. Training — Phase 1 (Frozen Backbone)\n\n"
    "Train only the custom head. Backbone weights are frozen."
))
cells.append(code_cell(
    "from src.train import build_callbacks, train_model, plot_training_history, save_final_model\n\n"
    "callbacks = build_callbacks(\n"
    "    checkpoint_path=os.path.join(MODELS_DIR, 'best_model.keras'),\n"
    "    csv_log_path=os.path.join(OUTPUTS_DIR, 'training_log.csv'),\n"
    ")\n\n"
    "history = train_model(\n"
    "    model,\n"
    "    train_dataset=(X_train, y_train),\n"
    "    val_dataset=(X_val, y_val),\n"
    "    epochs=EPOCHS,\n"
    "    class_weights=class_weights,\n"
    "    callbacks=callbacks,\n"
    ")\n\n"
    "plot_training_history(history, save_dir=FIGURES_DIR)\n"
    "save_final_model(model, save_dir=MODELS_DIR)"
))

# Cell 8 — Fine-tuning
cells.append(md_cell(
    "## 8. Training — Phase 2 (Fine-Tuning) _(optional)_\n\n"
    "Unfreeze top 30 layers of MobileNetV2 and retrain with lr=1e-5."
))
cells.append(code_cell(
    "from src.model import enable_fine_tuning\n"
    "from src.train import fine_tune_model\n\n"
    "model = enable_fine_tuning(model, learning_rate=FINE_TUNE_LR, unfreeze_last_n=30)\n\n"
    "initial_epoch = len(history.history['accuracy'])\n\n"
    "ft_history = fine_tune_model(\n"
    "    model,\n"
    "    train_dataset=(X_train, y_train),\n"
    "    val_dataset=(X_val, y_val),\n"
    "    initial_epoch=initial_epoch,\n"
    "    fine_tune_epochs=FINE_TUNE_EPOCHS,\n"
    "    class_weights=class_weights,\n"
    "    checkpoint_path=os.path.join(MODELS_DIR, 'best_model.keras'),\n"
    ")\n\n"
    "plot_training_history(history, fine_tune_history=ft_history, save_dir=FIGURES_DIR)\n"
    "print('Fine-tuning complete.')"
))

# Cell 9 — Evaluation
cells.append(md_cell(
    "## 9. Evaluation on Test Set\n\nAll metrics + confusion matrix + sample predictions."
))
cells.append(code_cell(
    "from src.evaluate import evaluate_model\n\n"
    "metrics = evaluate_model(\n"
    "    model,\n"
    "    X_test=X_test, y_test=y_test,\n"
    "    class_names=class_names,\n"
    "    save_dir=REPORTS_DIR,\n"
    "    figures_dir=FIGURES_DIR,\n"
    "    outputs_dir=OUTPUTS_DIR,\n"
    ")\n\n"
    "print('\\n--- FINAL TEST METRICS ---')\n"
    "for k, v in metrics.items():\n"
    "    if k != 'report_text':\n"
    "        print('  %-12s: %.4f  (%.2f%%)' % (k, v, v*100))"
))

# Cell 10 — Prediction Demo
cells.append(md_cell(
    "## 10. Prediction Demo\n\nSingle-image inference with confidence bar chart."
))
cells.append(code_cell(
    "import numpy as np\n"
    "from PIL import Image\n"
    "import matplotlib.pyplot as plt\n"
    "from src.predict import predict_image, print_prediction, save_prediction_visualization\n\n"
    "# Pick a random test image\n"
    "idx = np.random.randint(0, len(X_test))\n"
    "sample_img = X_test[idx]\n"
    "true_label  = class_names[np.argmax(y_test[idx])]\n\n"
    "# Save temporarily\n"
    "demo_path = os.path.join(OUTPUTS_DIR, 'demo_sample.jpg')\n"
    "Image.fromarray((sample_img * 255).astype('uint8')).save(demo_path)\n\n"
    "# Predict\n"
    "result = predict_image(\n"
    "    image_path=demo_path,\n"
    "    model_path=os.path.join(MODELS_DIR, 'best_model.keras'),\n"
    "    class_names=class_names,\n"
    ")\n\n"
    "print_prediction(result)\n"
    "print('True label:', true_label)\n\n"
    "save_prediction_visualization(demo_path, result,\n"
    "    save_path=os.path.join(OUTPUTS_DIR, 'single_prediction.png'))\n\n"
    "# Inline display\n"
    "fig, ax = plt.subplots(figsize=(5, 5))\n"
    "ax.imshow(sample_img)\n"
    "pred_short = result['predicted_class'].split('___')[-1].replace('_', ' ')\n"
    "true_short  = true_label.split('___')[-1].replace('_', ' ')\n"
    "col = 'green' if result['predicted_class'] == true_label else 'red'\n"
    "ax.set_title('True: %s\\nPred: %s (%.1f%%)' % (true_short, pred_short, result['confidence']*100),\n"
    "             color=col, fontweight='bold')\n"
    "ax.axis('off')\n"
    "plt.tight_layout()\n"
    "plt.show()"
))

# Cell 11 — Checklist
cells.append(md_cell("## 11. Deliverables Checklist"))
cells.append(code_cell(
    "def chk(path, label):\n"
    "    ok = os.path.isfile(path)\n"
    "    print(('OK  ' if ok else 'MISS'), label, ':', path)\n"
    "    return ok\n\n"
    "print('=' * 60)\n"
    "print('DELIVERABLES')\n"
    "print('=' * 60)\n"
    "chk(os.path.join(MODELS_DIR,  'best_model.keras'),          'Best model')\n"
    "chk(os.path.join(MODELS_DIR,  'final_model.keras'),         'Final model')\n"
    "chk(os.path.join(OUTPUTS_DIR, 'class_names.json'),          'Class names')\n"
    "chk(os.path.join(OUTPUTS_DIR, 'training_history.csv'),      'Training history')\n"
    "chk(os.path.join(REPORTS_DIR, 'classification_report.txt'), 'Classification report')\n"
    "chk(os.path.join(REPORTS_DIR, 'model_summary.txt'),         'Model summary')\n"
    "chk(os.path.join(FIGURES_DIR, 'class_distribution.png'),    'Class distribution')\n"
    "chk(os.path.join(FIGURES_DIR, 'sample_images_grid.png'),    'Sample images grid')\n"
    "chk(os.path.join(FIGURES_DIR, 'augmented_samples.png'),     'Augmented samples')\n"
    "chk(os.path.join(FIGURES_DIR, 'training_accuracy.png'),     'Accuracy curve')\n"
    "chk(os.path.join(FIGURES_DIR, 'training_loss.png'),         'Loss curve')\n"
    "chk(os.path.join(FIGURES_DIR, 'confusion_matrix.png'),      'Confusion matrix')\n"
    "chk(os.path.join(OUTPUTS_DIR, 'predictions_sample.png'),    'Sample predictions')\n"
    "print('=' * 60)"
))

nb = {
    'nbformat': 4,
    'nbformat_minor': 5,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10.0'}
    },
    'cells': cells
}

out = os.path.join('crop_disease_detection', 'notebooks', 'crop_disease_detection.ipynb')
with open(out, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print('Notebook written:', out)
