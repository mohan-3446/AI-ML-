"""
Evaluate a trained model on the VisDrone validation/test split.
Reports mAP@0.5, mAP@0.5:0.95, precision, recall (overall and per-class).

Usage:
    python scripts/evaluate.py --weights outputs/train/weights/best.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLOv8 model")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str,
                         default=str(Path(__file__).parent.parent / "configs" / "visdrone.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)

    metrics = model.val(data=args.data, imgsz=args.imgsz, split=args.split)

    print("\n=== Overall metrics ===")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")

    print("\n=== Per-class AP50 ===")
    names = metrics.names
    # metrics.box.ap50 is ordered by metrics.box.ap_class_index, NOT by raw
    # class id -- indexing names[i] directly here would silently mislabel
    # every class. Map through ap_class_index instead.
    for class_id, ap in zip(metrics.box.ap_class_index, metrics.box.ap50):
        print(f"{names[int(class_id)]:>16s}: {ap:.4f}")

    print("\nTip: small classes (pedestrian, bicycle, people) usually score "
          "lowest — that's expected on aerial footage and a good place to "
          "focus enhancement work (higher imgsz, tiling, more augmentation).")


if __name__ == "__main__":
    main()
