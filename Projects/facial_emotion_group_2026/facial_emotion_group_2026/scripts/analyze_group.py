from __future__ import annotations

import sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
from pathlib import Path

import cv2
from tensorflow import keras

from src.group_analysis import assign_clusters, detect_faces, predict_faces, save_outputs, summarize, annotate
from src.visualization import save_group_plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output-dir", default="outputs/group_analysis")
    ap.add_argument("--scale-factor", type=float, default=1.10)
    ap.add_argument("--min-neighbors", type=int, default=5)
    ap.add_argument("--min-face-size", type=int, default=30)
    ap.add_argument("--confidence-threshold", type=float, default=0.25)
    args = ap.parse_args()

    model = keras.models.load_model(args.model)
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(args.image)
    _, faces = detect_faces(image, args.scale_factor, args.min_neighbors, args.min_face_size)
    rows = predict_faces(model, image, faces, args.confidence_threshold)
    rows = assign_clusters(rows)
    summary = summarize(rows)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    annotated = annotate(image, rows)
    cv2.imwrite(str(out / "annotated_group.jpg"), annotated)
    save_outputs(rows, summary, out)
    save_group_plots(rows, out)
    print(summary)


if __name__ == "__main__":
    main()
