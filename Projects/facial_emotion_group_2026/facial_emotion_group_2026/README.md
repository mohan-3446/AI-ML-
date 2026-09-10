# Facial Emotion Recognition in Group Images (2026)

A clean, reproducible implementation of the project described in the supplied project report and supporting papers. The system trains a **13-layer Sequential CNN** on FER2013 and performs **multi-face emotion recognition on a group image** with OpenCV Haar Cascade, followed by statistical aggregation and clustering of individual predictions.

## What is implemented

1. **FER2013 ingestion** from the original `fer2013.csv` format or an image-folder layout.
2. **48×48 grayscale preprocessing** with normalization to `[0, 1]`.
3. **13-layer Sequential CNN** matching the architecture described in the supplied report:
   - Conv2D(32, 3×3, ReLU)
   - MaxPooling2D(2×2)
   - Dropout(0.25)
   - Conv2D(64, 3×3, ReLU)
   - MaxPooling2D(2×2)
   - Dropout(0.25)
   - Conv2D(128, 3×3, ReLU)
   - MaxPooling2D(2×2)
   - Dropout(0.25)
   - Flatten
   - Dense(1024, ReLU)
   - Dropout(0.50)
   - Dense(7, Softmax)
4. **Training + validation** with augmentation, class weights, early stopping and best-checkpoint saving.
5. **Evaluation** with accuracy, precision, recall, F1, confusion matrix and classification report.
6. **Group image inference** using OpenCV's Haar frontal-face detector; every detected face is cropped, resized and classified independently.
7. **Statistical group analysis**: counts, percentages, mean confidence, dominant emotion, mean class-probability distribution and Shannon entropy.
8. **Clustering** of face prediction-probability vectors using K-Means (when enough faces are present).
9. **Visualization** of the annotated group image, emotion distribution and confidence statistics.
10. **Real-time webcam mode** for multi-face detection.
11. **Streamlit UI** for a user-friendly image-analysis interface.
12. An **optional MobileNet transfer-learning baseline** is included because the supplied report also proposes MobileNet pretraining/fine-tuning as a methodology option. The primary resume-aligned model remains the 13-layer Sequential CNN.

## Dataset to download

Use FER2013. The dataset is 48×48 grayscale facial images across seven classes: Angry, Disgust, Fear, Happy, Sad, Surprise and Neutral. The original FER2013 distribution contains 28,709 training examples and 7,178 test examples; many modern mirrors expose the same data as `train/val/test` folders. See `DATASET_INSTRUCTIONS.md` for the exact download/placement procedure.

### Easiest option
Download an image-folder version that already contains:

```text
train/
  angry/ ...
  disgust/ ...
  fear/ ...
  happy/ ...
  neutral/ ...
  sad/ ...
  surprise/ ...
val/               # optional; the project can create its own validation split
  ...
test/
  ...
```

Put it under `data/raw/fer2013/`.

### Original CSV option
If you have `fer2013.csv`, put it at:

```text
data/raw/fer2013.csv
```

The loader understands the standard `emotion`, `pixels`, `Usage` columns.

## Install

Use Python 3.10–3.12 for the smoothest TensorFlow setup.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

For GPU training, install a TensorFlow build supported by your CUDA/cuDNN environment. The code itself does not assume a GPU.

## Train

From the project root:

```bash
python scripts/train.py --data data/raw/fer2013 --epochs 30 --batch-size 64
```

Or with the CSV:

```bash
python scripts/train.py --data data/raw/fer2013.csv --epochs 30 --batch-size 64
```

Outputs are written to `artifacts/`:

- `fer2013_sequential_cnn.keras`
- `training_history.csv`
- `classification_report.csv`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `training_curves.png`
- `metrics.json`

## Analyze a group image

```bash
python scripts/analyze_group.py \
  --model artifacts/fer2013_sequential_cnn.keras \
  --image path/to/group.jpg \
  --output-dir outputs/group_01
```

This creates:

- `annotated_group.jpg`
- `face_predictions.csv`
- `group_summary.json`
- `emotion_distribution.png`
- `confidence_distribution.png`
- `clusters.csv` (when K-Means is applicable)

## Real-time webcam

```bash
python scripts/realtime.py --model artifacts/fer2013_sequential_cnn.keras --camera 0
```

Press `q` to quit.

## Streamlit interface

```bash
streamlit run app.py
```

Upload a group image and the app will display detected faces, per-face predictions, aggregate statistics and plots.

## Design notes

The supplied project report describes FER2013 preprocessing at 48×48 grayscale, normalization by `255.0`, a 13-layer CNN, OpenCV Haar-based face detection, statistical aggregation and visualization. The supplied SCNN paper defines a different **spatial-temporal SCNN recurrent formulation** for video. This implementation therefore keeps the resume-aligned 13-layer image CNN as the primary model and treats the SCNN paper as architectural inspiration rather than pretending a static single-image CNN is the same as the paper's recurrent video SCNN.

The supplied report also mentions MobileNet pretraining/fine-tuning. An optional MobileNet path is included for experimentation, but it is not used by the primary group-image pipeline unless explicitly selected.

## Important evaluation point

The resume numbers **86% training / 66% validation** are project claims supplied by the user. This repository does **not** fabricate those results. Running the training pipeline on the selected dataset will produce the actual metrics for the current implementation.
