"""
Train a YOLOv8 model on the VisDrone dataset.

Usage:
    python scripts/train.py --epochs 50 --imgsz 640 --batch 16
    python scripts/train.py --model yolov8s.pt --epochs 100 --imgsz 960
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on VisDrone")
    parser.add_argument("--model", type=str,
                         default=str(Path(__file__).parent.parent / "yolov8n.pt"),
                         help="Base model to fine-tune (n/s/m/l/x sizes available)")
    parser.add_argument("--data", type=str,
                         default=str(Path(__file__).parent.parent / "configs" / "visdrone.yaml"),
                         help="Path to dataset yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640,
                         help="Input image size. Try 960/1280 for better small-object recall.")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu",
                         help="Inference device, e.g. 'cpu' or '0' for first GPU")
    parser.add_argument("--workers", type=int, default=0,
                         help="Data-loader workers; 0 is reliable on Windows/CPU")
    parser.add_argument("--project", type=str,
                         default=str(Path(__file__).parent.parent / "outputs"))
    parser.add_argument("--name", type=str, default="train")
    parser.add_argument("--patience", type=int, default=15,
                         help="Early stopping patience (epochs with no improvement)")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.epochs <= 0 or args.imgsz <= 0 or args.batch <= 0:
        raise ValueError("epochs, imgsz, and batch must be positive")
    if args.workers < 0:
        raise ValueError("workers must be zero or greater")
    if not Path(args.data).is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        # Augmentation tuned for small, dense aerial objects
        mosaic=1.0,
        scale=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    )

    print(f"\nTraining complete. Best weights saved under: "
          f"{args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
