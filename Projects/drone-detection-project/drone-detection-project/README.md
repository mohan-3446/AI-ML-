# Drone Footage Object Detection & Tracking

An end-to-end computer vision pipeline for detecting and tracking objects in
drone imagery with Ultralytics YOLO and the VisDrone dataset.

## Project Structure

```
drone-detection-project/
├── README.md
├── requirements.txt
├── configs/
│   └── visdrone.yaml
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── infer_image.py
│   ├── infer_video.py
│   ├── track.py
│   ├── export_onnx.py
│   └── benchmark.py
└── outputs/
```

## Setup

```bash
python -m venv venv
```

Activate the environment with `venv\Scripts\Activate.ps1` in Windows
PowerShell, or `source venv/bin/activate` on macOS/Linux. Then install the
dependencies:

```bash
pip install -r requirements.txt
```

This project is configured for CPU-first execution. For a CPU-only Windows
installation, install the CPU PyTorch wheel from the official PyTorch
installation selector if PyTorch is not already available. GPU users can pass
`--device 0` to the scripts that expose a device option.

## End-to-End Workflow

### 1. Download, convert, and train

The first training run downloads the official VisDrone2019-DET train,
validation, and test-dev archives using the `download` block in
`configs/visdrone.yaml`. It then converts the original comma-separated
annotations to YOLO format.

The download is about 2 GB and extraction/conversion needs about 4 GB of free
disk space. Run a CPU-friendly baseline with:

```bash
python scripts/train.py --epochs 50 --imgsz 640 --batch 2 --device cpu --workers 0
```

The bundled `yolov8n.pt` is an 80-class COCO base checkpoint, not a trained
VisDrone model. Fine-tuning creates the ten-class checkpoint at
`outputs/train/weights/best.pt`. CPU training can take a long time; use fewer
epochs for an initial smoke run, then repeat with the desired duration.

After conversion, the dataset has this structure:

```
datasets/VisDrone/
├── images/{train,val,test}/
└── labels/{train,val,test}/
```

The dataset and generated outputs are excluded from Git. If the dataset is
prepared manually, create the same structure with one YOLO label file matching
each image; training will then skip the download.

### 2. Evaluate on validation data

Use the labeled validation split for local metrics:

```bash
python scripts/evaluate.py --weights outputs/train/weights/best.pt --device cpu
```

This reports mAP@0.5, mAP@0.5:0.95, precision, recall, and per-class AP.
VisDrone test-dev is intended for inference or submission workflows; public
ground-truth labels are not available for ordinary local metric evaluation.

### 3. Run image or video inference

```bash
python scripts/infer_image.py --weights outputs/train/weights/best.pt --source path/to/image.jpg --device cpu
python scripts/infer_video.py --weights outputs/train/weights/best.pt --source path/to/video.mp4 --device cpu
```

Annotated results are saved under `outputs/predictions/` by default.

### 4. Track objects across video frames

```bash
python scripts/track.py --weights outputs/train/weights/best.pt --source path/to/video.mp4 --device cpu
```

Tracking uses ByteTrack, built into Ultralytics, to assign persistent IDs.

### 5. Export and benchmark

Export the trained model to ONNX, then compare it with PyTorch:

```bash
python scripts/export_onnx.py --weights outputs/train/weights/best.pt --device cpu
python scripts/benchmark.py --pt outputs/train/weights/best.pt --onnx outputs/train/weights/best.onnx --device cpu
```

The benchmark aligns PyTorch with ONNX Runtime's CPU execution provider and
reports latency and FPS. It uses synthetic images for a repeatable performance
comparison; it does not measure detection accuracy.

## Possible Extensions

- Tile large frames to improve small-object recall.
- Compare 640, 960, and 1280 input sizes.
- Add thermal or infrared imagery for multimodal experiments.
- Wrap inference in a FastAPI service or deploy it to an edge device.
- Use low-confidence predictions to guide additional annotation.

## Concepts Covered

| Area | Implementation |
|---|---|
| Object detection | `train.py`, `infer_image.py` |
| Small/dense object handling | Resolution and tiling experiments |
| Evaluation metrics | `evaluate.py` |
| Multi-object tracking | `track.py` |
| Model export and optimization | `export_onnx.py`, `benchmark.py` |
| Performance measurement | `benchmark.py` |
| Dataset configuration | `configs/visdrone.yaml` |
