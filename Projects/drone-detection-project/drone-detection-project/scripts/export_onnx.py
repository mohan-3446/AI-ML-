"""
Export a trained PyTorch (.pt) model to ONNX format for faster,
more portable inference (e.g. deployment on edge devices).

Usage:
    python scripts/export_onnx.py --weights outputs/train/weights/best.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLOv8 model to ONNX")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--simplify", action=argparse.BooleanOptionalAction, default=True,
                         help="Simplify the ONNX graph (fewer nodes, faster)")
    parser.add_argument("--dynamic", action="store_true", default=False,
                         help="Allow dynamic input shapes (useful if you'll vary imgsz at inference)")
    parser.add_argument("--half", action="store_true", default=False,
                         help="Export in FP16 for extra speed on supported hardware")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Export device, e.g. 'cpu' or '0' for first GPU")
    return parser.parse_args()


def main():
    args = parse_args()
    if not Path(args.weights).is_file():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if args.imgsz <= 0:
        raise ValueError("imgsz must be positive")
    if args.half and args.device == "cpu":
        raise ValueError("FP16 export is not supported for the CPU workflow; choose a GPU device")
    model = YOLO(args.weights)

    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        simplify=args.simplify,
        dynamic=args.dynamic,
        half=args.half,
        device=args.device,
    )

    print(f"ONNX model exported to: {onnx_path}")
    print("Next: run scripts/benchmark.py to compare PyTorch vs ONNX speed.")


if __name__ == "__main__":
    main()
