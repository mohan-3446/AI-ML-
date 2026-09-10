"""
Multi-object tracking on video: detect + assign persistent IDs across frames
using ByteTrack (built into Ultralytics).

Usage:
    python scripts/track.py --weights outputs/train/weights/best.pt --source path/to/video.mp4
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Track objects across a video")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu",
                        help="Inference device, e.g. 'cpu' or '0' for first GPU")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml",
                         help="'bytetrack.yaml' or 'botsort.yaml'")
    parser.add_argument("--out", type=str,
                         default=str(Path(__file__).parent.parent / "outputs" / "predictions" / "tracked.mp4"))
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

    # stream=True yields one Results object per frame instead of buffering
    # the whole video in RAM -- required for real (long) drone footage.
    results_generator = model.track(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        tracker=args.tracker,
        persist=True,
        stream=True,
        verbose=False,
    )

    writer = None
    seen_ids = {}
    frame_count = 0

    for r in results_generator:
        annotated = r.plot()

        if writer is None:
            h, w = annotated.shape[:2]
            cap = cv2.VideoCapture(args.source)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            cap.release()
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not writer.isOpened():
                raise IOError(f"Could not open output video: {args.out}")

        writer.write(annotated)
        frame_count += 1

        if r.boxes.id is None:
            continue
        for cls_id, track_id in zip(r.boxes.cls.tolist(), r.boxes.id.tolist()):
            cls_name = r.names[int(cls_id)]
            seen_ids.setdefault(cls_name, set()).add(int(track_id))

    if writer is not None:
        writer.release()

    print(f"\nProcessed {frame_count} frames")
    print("\n=== Unique objects tracked per class ===")
    if not seen_ids:
        print("  (no tracked objects -- expected if the model/weights don't "
              "recognize objects in this footage, e.g. a base COCO model on "
              "footage outside its training classes)")
    for cls_name, ids in seen_ids.items():
        print(f"{cls_name:>16s}: {len(ids)} unique tracks")

    print(f"\nAnnotated video with track IDs saved to: {args.out}")


if __name__ == "__main__":
    main()
