from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def save_group_plots(rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    usable = [r for r in rows if r["accepted"]]
    counts = [sum(r["emotion"] == c for r in usable) for c in CLASS_NAMES]
    plt.figure(figsize=(9, 5))
    sns.barplot(x=CLASS_NAMES, y=counts)
    plt.ylabel("Detected faces")
    plt.xlabel("Emotion")
    plt.title("Group Emotion Distribution")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(output_dir / "emotion_distribution.png", dpi=180)
    plt.close()

    confs = [r["confidence"] for r in usable]
    plt.figure(figsize=(8, 5))
    if confs:
        plt.hist(confs, bins=min(10, max(3, len(confs))))
    plt.xlabel("Prediction confidence")
    plt.ylabel("Faces")
    plt.title("Prediction Confidence Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "confidence_distribution.png", dpi=180)
    plt.close()
