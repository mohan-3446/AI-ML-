# Drone Footage Object Detection & Tracking

An end-to-end computer vision pipeline that detects, classifies, and tracks
objects (pedestrians, cars, vans, trucks, buses, bicycles, motorbikes, etc.)
in real drone footage, using the **VisDrone** dataset.

This project is designed to demonstrate the exact skill set needed for
CV/vision-intelligence research roles: small/dense object detection,
real-time inference optimization, multi-object tracking, and scalable
data pipelines — applied here to an open, civilian drone dataset.

## Why VisDrone?

VisDrone is a large-scale benchmark of real drone-captured video and images,
annotated with 10 object categories (pedestrian, person, car, van, truck,
bus, motor, bicycle, awning-tricycle, tricycle). Objects are small, dense,
and viewed from steep aerial angles — the same core challenges you'd face
in any aerial/satellite detection system.

## Project Structure

```
drone-detection-project/
├── README.md
├── requirements.txt
├── configs/
│   └── visdrone.yaml          # dataset + class config (Ultralytics format)
├── scripts/
│   ├── train.py               # train YOLOv8 on VisDrone
│   ├── evaluate.py            # compute mAP, precision/recall
│   ├── infer_image.py         # run detection on a single image
│   ├── infer_video.py         # run detection on video, draw boxes
│   ├── track.py               # multi-object tracking (ByteTrack)
│   ├── export_onnx.py         # export trained model to ONNX
│   └── benchmark.py           # compare FPS: PyTorch vs ONNX
├── notebooks/
│   └── explore_dataset.ipynb  # (placeholder) data exploration
└── outputs/                   # trained weights, exported models, results
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Step-by-Step Workflow

### 1. Train a baseline model
```bash
python scripts/train.py --epochs 50 --imgsz 640 --batch 16
```
Ultralytics automatically downloads the VisDrone dataset the first time
`configs/visdrone.yaml` is referenced.

### 2. Evaluate
```bash
python scripts/evaluate.py --weights outputs/train/weights/best.pt
```
Reports mAP@0.5, mAP@0.5:0.95, precision, recall per class — small objects
(pedestrians, bicycles) are usually the hardest; expect lower AP there.

### 3. Run inference
```bash
python scripts/infer_image.py --weights outputs/train/weights/best.pt --source path/to/image.jpg
python scripts/infer_video.py --weights outputs/train/weights/best.pt --source path/to/video.mp4
```

### 4. Add tracking
```bash
python scripts/track.py --weights outputs/train/weights/best.pt --source path/to/video.mp4
```
Uses ByteTrack (built into Ultralytics) to assign persistent IDs across frames.

### 5. Optimize for real-time use
```bash
python scripts/export_onnx.py --weights outputs/train/weights/best.pt
python scripts/benchmark.py --pt outputs/train/weights/best.pt --onnx outputs/train/weights/best.onnx
```
This prints FPS and latency for both formats so you can quantify the
speed-up — a concrete number to put on your resume/report.

## Enhancement Ideas (next steps)

- **Tile large frames** before inference to boost small-object recall
  (split into overlapping patches, detect, then merge boxes back with NMS)
- **Higher input resolution** (960/1280 instead of 640) — trades speed for
  small-object accuracy; measure the trade-off with `benchmark.py`
- **Multi-modal fusion**: pair with a thermal/IR dataset (e.g. FLIR ADAS)
  and experiment with early vs. late fusion
- **Deploy**: wrap `infer_video.py` in a small FastAPI service, or run the
  ONNX model on a Jetson/Raspberry Pi for a true edge-deployment demo
- **Active learning loop**: use model confidence to flag low-confidence
  frames for manual re-annotation, then retrain

## Concepts This Project Covers

| Area | Where it shows up |
|---|---|
| Object detection (YOLO) | `train.py`, `infer_image.py` |
| Small/dense object handling | tiling extension, resolution experiments |
| Evaluation metrics (mAP, IoU, precision/recall) | `evaluate.py` |
| Multi-object tracking | `track.py` (ByteTrack) |
| Model export & optimization | `export_onnx.py`, `benchmark.py` |
| Real-time performance measurement | `benchmark.py` |
| Data pipeline / config management | `configs/visdrone.yaml` |
