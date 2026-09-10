"""
Run detection frame-by-frame on a video and write an annotated output video.

Usage:
    python scripts/infer_video.py --weights outputs/train/weights/best.pt --source path/to/video.mp4
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on a video")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--source", type=str, required=True, help="Path to input video")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu",
                        help="Inference device, e.g. 'cpu' or '0' for first GPU")
    parser.add_argument("--out", type=str,
                         default=str(Path(__file__).parent.parent / "outputs" / "predictions" / "annotated.mp4"))
    return parser.parse_args()


def main():
    args = parse_args()
    if not Path(args.weights).is_file():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not Path(args.source).is_file():
        raise FileNotFoundError(f"Video source not found: {args.source}")
    if args.imgsz <= 0 or not 0 <= args.conf <= 1:
        raise ValueError("imgsz must be positive and conf must be between 0 and 1")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError(f"Video source has invalid dimensions: {args.source}")

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise IOError(f"Could not open output video: {args.out}")

    frame_count = 0
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, conf=args.conf, imgsz=args.imgsz,
                    device=args.device, verbose=False)
        annotated = results[0].plot()
        writer.write(annotated)
        frame_count += 1

    cap.release()
    writer.release()

    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    print(f"Processed {frame_count} frames in {elapsed:.1f}s ({avg_fps:.1f} FPS)")
    print(f"Saved annotated video to: {args.out}")


if __name__ == "__main__":
    main()
