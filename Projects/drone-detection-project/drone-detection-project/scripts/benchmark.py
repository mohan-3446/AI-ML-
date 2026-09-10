"""
Benchmark inference speed: PyTorch (.pt) vs exported ONNX (.onnx).
Prints average latency (ms) and FPS for each, over a set number of runs.

Usage:
    python scripts/benchmark.py --pt outputs/train/weights/best.pt --onnx outputs/train/weights/best.onnx
"""
import argparse
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX inference speed")
    parser.add_argument("--pt", type=str, required=True, help="Path to .pt weights")
    parser.add_argument("--onnx", type=str, required=True, help="Path to .onnx weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=50, help="Number of timed inference runs")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup runs (not timed)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Execution device; use 'cpu' for aligned CPU comparison")
    return parser.parse_args()


def benchmark_model(model_path, imgsz, runs, warmup, device):
    model = YOLO(model_path)
    # Dummy input: random image, same size as training
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(warmup):
        model.predict(source=dummy, imgsz=imgsz, device=device, verbose=False)

    start = time.time()
    for _ in range(runs):
        model.predict(source=dummy, imgsz=imgsz, device=device, verbose=False)
    elapsed = time.time() - start

    avg_latency_ms = (elapsed / runs) * 1000
    fps = runs / elapsed
    return avg_latency_ms, fps


def main():
    args = parse_args()
    if not Path(args.pt).is_file():
        raise FileNotFoundError(f"PyTorch model not found: {args.pt}")
    if not Path(args.onnx).is_file():
        raise FileNotFoundError(f"ONNX model not found: {args.onnx}")
    if args.imgsz <= 0:
        raise ValueError("imgsz must be positive")
    if args.runs <= 0:
        raise ValueError("runs must be greater than zero")
    if args.warmup < 0:
        raise ValueError("warmup must be zero or greater")
    provider = "CPUExecutionProvider" if args.device == "cpu" else "CUDAExecutionProvider"
    if provider not in ort.get_available_providers():
        raise RuntimeError(
            f"ONNX Runtime provider {provider} is unavailable. "
            f"Available providers: {ort.get_available_providers()}"
        )

    print(f"Execution device: {args.device}; ONNX Runtime provider: {provider}")
    print(f"Benchmarking PyTorch model ({args.runs} runs, imgsz={args.imgsz})...")
    pt_latency, pt_fps = benchmark_model(args.pt, args.imgsz, args.runs, args.warmup, args.device)

    print(f"Benchmarking ONNX model ({args.runs} runs, imgsz={args.imgsz})...")
    onnx_latency, onnx_fps = benchmark_model(args.onnx, args.imgsz, args.runs, args.warmup, args.device)

    print("\n=== Results ===")
    print(f"{'Format':<10}{'Avg Latency (ms)':<20}{'FPS':<10}")
    print(f"{'PyTorch':<10}{pt_latency:<20.2f}{pt_fps:<10.1f}")
    print(f"{'ONNX':<10}{onnx_latency:<20.2f}{onnx_fps:<10.1f}")

    speedup = pt_latency / onnx_latency if onnx_latency > 0 else 0
    print(f"\nONNX is {speedup:.2f}x the speed of PyTorch on this hardware.")
    print("Use this number in your write-up as concrete evidence of "
          "'optimizing models for real-time performance.'")


if __name__ == "__main__":
    main()
