"""
Run detection on a single image and save the annotated result.

Usage:
    python scripts/infer_image.py --weights outputs/train/weights/best.pt --source path/to/image.jpg
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on an image")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--source", type=str, required=True, help="Path to input image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", type=str, default=str(Path(__file__).parent.parent / "outputs" / "predictions"))
    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    results = model.predict(source=args.source, conf=args.conf, imgsz=args.imgsz)

    for r in results:
        annotated = r.plot()  # numpy array (BGR) with boxes/labels drawn
        out_path = Path(args.out) / f"pred_{Path(args.source).name}"
        cv2.imwrite(str(out_path), annotated)

        print(f"Detections: {len(r.boxes)}")
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            print(f"  {r.names[cls_id]:>16s}  conf={conf:.2f}")

        print(f"Saved annotated image to: {out_path}")


if __name__ == "__main__":
    main()
