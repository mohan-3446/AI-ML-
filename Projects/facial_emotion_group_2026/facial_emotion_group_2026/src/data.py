from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CLASS_TO_INDEX = {name.lower(): i for i, name in enumerate(CLASS_NAMES)}
ALIASES = {"disguist": "disgust", "surprised": "surprise", "anger": "angry"}


def _canonical_class(name: str) -> str:
    key = str(name).strip().lower().replace(" ", "")
    key = ALIASES.get(key, key)
    if key not in CLASS_TO_INDEX:
        raise ValueError(f"Unknown emotion class: {name}")
    return key


def load_fer_csv(csv_path: str | os.PathLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load standard FER2013 CSV and return X, y and usage strings."""
    df = pd.read_csv(csv_path)
    required = {"emotion", "pixels"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    x = np.stack([
        np.asarray(row.split(), dtype=np.uint8).reshape(48, 48)
        for row in df["pixels"].astype(str)
    ])
    y = df["emotion"].astype(int).to_numpy()
    usage = df["Usage"].astype(str).to_numpy() if "Usage" in df.columns else np.array(["Training"] * len(df))
    x = x[..., None].astype("float32") / 255.0
    return x, y, usage


def make_tf_datasets_from_csv(csv_path, validation_split=0.15, batch_size=64, seed=42):
    x, y, usage = load_fer_csv(csv_path)
    train_mask = np.char.lower(usage) == "training"
    test_mask = np.char.lower(usage) != "training"
    x_train_all, y_train_all = x[train_mask], y[train_mask]
    x_test, y_test = x[test_mask], y[test_mask]
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_all,
        y_train_all,
        test_size=validation_split,
        random_state=seed,
        stratify=y_train_all,
    )
    train_gen = ImageDataGenerator(
        rotation_range=12,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.10,
        horizontal_flip=True,
    )
    train_ds = train_gen.flow(x_train, tf.keras.utils.to_categorical(y_train, 7), batch_size=batch_size, shuffle=True, seed=seed)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, tf.keras.utils.to_categorical(y_val, 7))).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, tf.keras.utils.to_categorical(y_test, 7))).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds, y_train, y_val, y_test


def make_directory_datasets(root, image_size=(48, 48), validation_split=0.15, batch_size=64, seed=42):
    """Load train/val/test or a single class-folder tree."""
    root = Path(root)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"
    common = dict(
        target_size=image_size,
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="categorical",
    )
    if train_dir.is_dir():
        train_gen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            validation_split=validation_split if not val_dir.is_dir() else 0.0,
            rotation_range=12,
            width_shift_range=0.10,
            height_shift_range=0.10,
            zoom_range=0.10,
            horizontal_flip=True,
        )
        if val_dir.is_dir():
            train_ds = train_gen.flow_from_directory(train_dir, shuffle=True, seed=seed, **common)
            val_ds = ImageDataGenerator(rescale=1.0 / 255.0).flow_from_directory(val_dir, shuffle=False, **common)
        else:
            train_ds = train_gen.flow_from_directory(train_dir, subset="training", shuffle=True, seed=seed, **common)
            val_ds = train_gen.flow_from_directory(train_dir, subset="validation", shuffle=False, seed=seed, **common)
    else:
        train_gen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            validation_split=validation_split,
            rotation_range=12,
            width_shift_range=0.10,
            height_shift_range=0.10,
            zoom_range=0.10,
            horizontal_flip=True,
        )
        train_ds = train_gen.flow_from_directory(root, subset="training", shuffle=True, seed=seed, **common)
        val_ds = train_gen.flow_from_directory(root, subset="validation", shuffle=False, seed=seed, **common)
    if test_dir.is_dir():
        test_ds = ImageDataGenerator(rescale=1.0 / 255.0).flow_from_directory(test_dir, shuffle=False, **common)
    else:
        test_ds = val_ds
    return train_ds, val_ds, test_ds


def compute_class_weights(labels):
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    total = counts.sum()
    return {i: float(total / (len(CLASS_NAMES) * c)) if c else 1.0 for i, c in enumerate(counts)}
