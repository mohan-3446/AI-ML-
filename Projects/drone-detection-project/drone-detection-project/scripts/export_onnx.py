"""
Export a trained PyTorch (.pt) model to ONNX format for faster,
more portable inference (e.g. deployment on edge devices).

Usage:
    python scripts/export_onnx.py --weights outputs/train/weights/best.pt
"""
import argparse

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLOv8 model to ONNX")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--simplify", action="store_true", default=True,
                         help="Simplify the ONNX graph (fewer nodes, faster)")
    parser.add_argument("--dynamic", action="store_true", default=False,
                         help="Allow dynamic input shapes (useful if you'll vary imgsz at inference)")
    parser.add_argument("--half", action="store_true", default=False,
                         help="Export in FP16 for extra speed on supported hardware")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)

    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        simplify=args.simplify,
        dynamic=args.dynamic,
        half=args.half,
    )

    print(f"ONNX model exported to: {onnx_path}")
    print("Next: run scripts/benchmark.py to compare PyTorch vs ONNX speed.")


if __name__ == "__main__":
    main()
