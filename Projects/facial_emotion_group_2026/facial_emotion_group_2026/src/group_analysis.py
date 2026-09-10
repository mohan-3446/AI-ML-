from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def load_face_detector():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar cascade: {path}")
    return detector


def detect_faces(image_bgr, scale_factor=1.10, min_neighbors=5, min_size=30):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = load_face_detector().detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(min_size, min_size),
    )
    return gray, faces


def preprocess_face(gray_face):
    crop = cv2.resize(gray_face, (48, 48), interpolation=cv2.INTER_AREA)
    x = crop.astype("float32") / 255.0
    return x[np.newaxis, ..., np.newaxis]


def predict_faces(model, image_bgr, faces, confidence_threshold=0.25):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    rows = []
    for i, (x, y, w, h) in enumerate(faces, start=1):
        crop = gray[y:y+h, x:x+w]
        batch = preprocess_face(crop)
        prob = model.predict(batch, verbose=0)[0]
        idx = int(np.argmax(prob))
        conf = float(prob[idx])
        rows.append({
            "face_id": i,
            "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "emotion": CLASS_NAMES[idx],
            "confidence": conf,
            "accepted": bool(conf >= confidence_threshold),
            "probabilities": prob.tolist(),
        })
    return rows


def assign_clusters(rows, n_clusters_max=3):
    usable = [r for r in rows if r["accepted"]]
    if len(usable) < 3:
        for r in rows:
            r["cluster"] = 0 if r["accepted"] else -1
        return rows
    matrix = np.array([r["probabilities"] for r in usable], dtype=np.float32)
    k = min(n_clusters_max, len(usable))
    kmeans = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = kmeans.fit_predict(matrix)
    cluster_iter = iter(labels.tolist())
    for r in rows:
        r["cluster"] = int(next(cluster_iter)) if r["accepted"] else -1
    return rows


def summarize(rows):
    usable = [r for r in rows if r["accepted"]]
    if not usable:
        return {
            "faces_detected": len(rows),
            "faces_used": 0,
            "dominant_emotion": None,
            "emotion_counts": {c: 0 for c in CLASS_NAMES},
            "emotion_percentages": {c: 0.0 for c in CLASS_NAMES},
            "mean_confidence": 0.0,
            "emotion_entropy": 0.0,
            "interpretation": "No face prediction met the confidence threshold.",
        }
    labels = [r["emotion"] for r in usable]
    counts = {c: labels.count(c) for c in CLASS_NAMES}
    n = len(usable)
    percentages = {c: round(100.0 * v / n, 2) for c, v in counts.items()}
    probs = np.array([r["probabilities"] for r in usable])
    mean_prob = probs.mean(axis=0)
    entropy = float(-np.sum(np.where(mean_prob > 0, mean_prob * np.log2(mean_prob), 0.0)))
    dominant = CLASS_NAMES[int(np.argmax(mean_prob))]
    mean_conf = float(np.mean([r["confidence"] for r in usable]))
    return {
        "faces_detected": len(rows),
        "faces_used": n,
        "dominant_emotion": dominant,
        "emotion_counts": counts,
        "emotion_percentages": percentages,
        "mean_confidence": round(mean_conf, 4),
        "emotion_entropy_bits": round(entropy, 4),
        "mean_emotion_probability": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, mean_prob)},
        "interpretation": f"The dominant predicted group emotion is {dominant}; this summarizes model predictions and is not a ground-truth psychological assessment.",
    }


def annotate(image_bgr, rows):
    out = image_bgr.copy()
    for r in rows:
        color = (0, 200, 0) if r["accepted"] else (0, 165, 255)
        x, y, w, h = r["x"], r["y"], r["w"], r["h"]
        text = f"{r['emotion']} {r['confidence']*100:.0f}%"
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
        cv2.putText(out, text, (x, max(20, y-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return out


def save_outputs(rows, summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    flat = []
    for r in rows:
        entry = {k: v for k, v in r.items() if k != "probabilities"}
        flat.append(entry)
    pd.DataFrame(flat).to_csv(output_dir / "face_predictions.csv", index=False)

    prob_rows = []
    for r in rows:
        item = {"face_id": r["face_id"], "cluster": r.get("cluster", -1), "emotion": r["emotion"], "confidence": r["confidence"]}
        item.update({f"prob_{c.lower()}": p for c, p in zip(CLASS_NAMES, r["probabilities"])})
        prob_rows.append(item)
    pd.DataFrame(prob_rows).to_csv(output_dir / "face_probability_vectors.csv", index=False)
    if any(r.get("accepted") and r.get("cluster", -1) >= 0 for r in rows):
        cluster_rows = [r for r in flat if r.get("accepted") and r.get("cluster", -1) >= 0]
        pd.DataFrame(cluster_rows).to_csv(output_dir / "clusters.csv", index=False)
    (output_dir / "group_summary.json").write_text(json.dumps(summary, indent=2))
