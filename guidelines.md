# Crop Disease Detection Project — Agent Guidelines

These rules explain how to build the project safely and without confusion.

---

## 1. Stay Focused on One Problem
This project is about **image classification** for plant disease detection.

Do not switch to unrelated tasks such as:
- object detection
- clustering
- anomaly detection
- RNNs
- YOLO
- transformers

Only expand later if the user explicitly asks.

---

## 2. Prefer the Fastest Reliable Solution
If time is limited:
- use transfer learning
- keep the model lightweight
- avoid training a deep CNN from scratch

Best practical choice:
- MobileNetV2 or EfficientNetB0

These are easier to train and usually good enough for a semester project.

---

## 3. Use a Folder-Based Dataset
Assume the dataset is arranged like this:

```text
dataset/
  class_1/
  class_2/
  class_3/
```

The folder name should become the label.

Do not require manual labeling unless the dataset is raw and the user specifically asks for it.

---

## 4. Handle Broken or Missing Images
Before training:
- verify images can be opened
- skip corrupted files safely
- log any removed files

Never let one bad file crash the whole pipeline.

---

## 5. Keep Preprocessing Consistent
Whatever preprocessing is used in training must also be used in prediction.

Required:
- resizing
- normalization
- label encoding
- shuffling

If augmentation is used, apply it only to the training set.

---

## 6. Avoid Data Leakage
Do not mix test images into training or validation.

Correct order:
- train
- validation
- test

If the dataset already has train/test folders, respect them.

---

## 7. Keep EDA Simple but Complete
EDA should include:
- class counts
- sample images
- one or two basic plots
- dataset summary

Do not overcomplicate EDA with unnecessary statistics that do not help the report.

---

## 8. Train in a Reproducible Way
Set seeds if practical.
Use callbacks:
- EarlyStopping
- ModelCheckpoint

Save:
- model weights or final model
- training history
- plots

---

## 9. Use Proper Evaluation Metrics
Do not rely on accuracy only.

Always include:
- accuracy
- precision
- recall
- F1-score
- confusion matrix

If the classes are imbalanced, discuss that in the report.

---

## 10. Keep the Project Presentable
The final output should show:
- data understanding
- preprocessing
- modeling
- evaluation
- prediction demo

The project should look complete even if it is not a huge research system.

---

## 11. Make Reasonable Choices
Use moderate image size:
- `128x128` for speed
- `224x224` for transfer learning

Use a small number of epochs first.
Only increase complexity if needed.

---

## 12. Time-Saving Strategy
If the user is short on time:
1. Use a pre-labeled dataset
2. Use transfer learning
3. Show EDA with plots
4. Train for a limited number of epochs
5. Build a simple image prediction demo

That is enough for a strong semester project.

---

## 13. What to Save
Save these files if possible:
- trained model
- label mapping
- training plot images
- evaluation report
- sample prediction images

---

## 14. Final Quality Check
Before finishing, confirm:
- dataset loads correctly
- model trains without errors
- validation works
- test metrics are printed
- prediction on a new image works

If any of these fail, fix them before ending the project.

---

## 15. Final Goal
The final repository should clearly show this pipeline:

**Data Loading → Cleaning → Preprocessing → EDA → Training → Evaluation → Prediction Demo**

This is the definition of a finished semester project.