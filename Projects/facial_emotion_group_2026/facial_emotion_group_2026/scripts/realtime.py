from __future__ import annotations

import sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import cv2
from tensorflow import keras

from src.group_analysis import assign_clusters, detect_faces, predict_faces, summarize, annotate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--confidence-threshold", type=float, default=0.25)
    args = ap.parse_args()
    model = keras.models.load_model(args.model)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {args.camera}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        _, faces = detect_faces(frame)
        rows = predict_faces(model, frame, faces, args.confidence_threshold)
        rows = assign_clusters(rows)
        output = annotate(frame, rows)
        summary = summarize(rows)
        cv2.putText(output, f"Group: {summary['dominant_emotion'] or 'N/A'} | Faces: {summary['faces_used']}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Facial Emotion Recognition - q to quit", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
