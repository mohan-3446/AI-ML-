from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import streamlit as st
from tensorflow import keras

from src.group_analysis import assign_clusters, detect_faces, predict_faces, summarize, annotate
from src.visualization import save_group_plots

st.set_page_config(page_title="Group Facial Emotion Recognition", layout="wide")
st.title("Facial Emotion Recognition in Group Images")
st.caption("13-layer Sequential CNN + OpenCV Haar multi-face detection + statistical group analysis")

model_path = st.text_input("Model path", "artifacts/fer2013_sequential_cnn.keras")
upload = st.file_uploader("Upload a group image", type=["jpg", "jpeg", "png"])
threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.05)

if upload is not None:
    data = upload.getvalue()
    image = cv2.imdecode(__import__('numpy').frombuffer(data, dtype='uint8'), cv2.IMREAD_COLOR)
    if not Path(model_path).exists():
        st.error(f"Model not found: {model_path}. Train the model first.")
        st.stop()
    model = keras.models.load_model(model_path)
    _, faces = detect_faces(image)
    rows = predict_faces(model, image, faces, threshold)
    rows = assign_clusters(rows)
    summary = summarize(rows)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(cv2.cvtColor(annotate(image, rows), cv2.COLOR_BGR2RGB), caption="Per-face predictions")
    with col2:
        st.metric("Faces detected", summary["faces_detected"])
        st.metric("Faces used", summary["faces_used"])
        st.metric("Dominant emotion", summary["dominant_emotion"] or "N/A")
        st.metric("Mean confidence", f"{summary['mean_confidence']*100:.1f}%")
        st.metric("Emotion entropy", f"{summary.get('emotion_entropy_bits', 0):.2f} bits")

    st.subheader("Individual predictions")
    import pandas as pd
    st.dataframe(pd.DataFrame([{k: v for k, v in r.items() if k != 'probabilities'} for r in rows]), use_container_width=True)
    st.subheader("Group statistics")
    st.json(summary)

    with tempfile.TemporaryDirectory() as td:
        save_group_plots(rows, td)
        a, b = st.columns(2)
        with a:
            st.image(str(Path(td) / "emotion_distribution.png"))
        with b:
            st.image(str(Path(td) / "confidence_distribution.png"))
