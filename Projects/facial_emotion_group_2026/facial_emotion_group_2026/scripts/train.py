from __future__ import annotations

import sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import compute_class_weights, make_directory_datasets, make_tf_datasets_from_csv
from src.evaluation import evaluate_predictions, plot_training
from src.model import CLASS_NAMES, build_sequential_cnn


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="FER2013 CSV or image-folder root")
    ap.add_argument("--output-dir", default="artifacts")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--validation-split", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    args = ap.parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data)
    if data_path.is_file() and data_path.suffix.lower() == ".csv":
        train_ds, val_ds, test_ds, y_train, y_val, y_test = make_tf_datasets_from_csv(
            data_path, args.validation_split, args.batch_size, args.seed
        )
        class_weights = compute_class_weights(y_train)
        train_steps = None
        val_steps = None
    else:
        train_ds, val_ds, test_ds = make_directory_datasets(
            data_path, validation_split=args.validation_split, batch_size=args.batch_size, seed=args.seed
        )
        # flow_from_directory exposes integer class ids for class weights without materializing images.
        class_counts = np.bincount(train_ds.classes, minlength=len(CLASS_NAMES))
        total = class_counts.sum()
        class_weights = {i: float(total / (len(CLASS_NAMES) * c)) if c else 1.0 for i, c in enumerate(class_counts)}
        train_steps = None
        val_steps = None
        y_test = None

    model = build_sequential_cnn(learning_rate=args.learning_rate)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            out / "fer2013_sequential_cnn.keras", monitor="val_accuracy", save_best_only=True, mode="max"
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=7, min_delta=0.001, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        tf.keras.callbacks.CSVLogger(out / "training_history.csv"),
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    plot_training(history, out)

    # Evaluate test set. For an image-folder test generator, get predictions and true labels directly.
    y_prob = model.predict(test_ds, verbose=1)
    if hasattr(test_ds, "classes"):
        y_true = test_ds.classes[: len(y_prob)]
    elif y_test is not None:
        y_true = y_test[: len(y_prob)]
    else:
        raise RuntimeError("Unable to determine test labels")
    metrics, _, _ = evaluate_predictions(y_true, y_prob, CLASS_NAMES, out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
