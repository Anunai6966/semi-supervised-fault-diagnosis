"""Train the semi-supervised fault-diagnosis model and save it.

Pipeline: load data -> split -> scale -> features -> SelfTrainingClassifier
(RandomForest base) -> metrics -> save with joblib.

Run:  python src/train_model.py                       (synthetic data)
      python src/train_model.py --data data/sensors.csv --label-col fault
"""
import argparse
import logging
import os
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (SENSOR_COLS, UNLABELLED, extract_features,  # noqa: E402
                    make_synthetic, mask_labels)

MODEL_DIR = "saved_models"
SEED = 42
log = logging.getLogger("train")


def build_and_train(X_train, y_semi, seed=SEED, threshold=0.9):
    """Fit scaler + feature extraction + self-training model. Returns (scaler, model)."""
    scaler = StandardScaler().fit(X_train)
    feats = extract_features(scaler.transform(X_train))
    model = SelfTrainingClassifier(
        RandomForestClassifier(n_estimators=200, random_state=seed),
        threshold=threshold)
    model.fit(feats, y_semi)
    return scaler, model


def evaluate(model, scaler, X_test, y_test, out_dir="results"):
    """Print metrics and save a confusion-matrix figure."""
    pred = model.predict(extract_features(scaler.transform(X_test)))
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    print(f"Accuracy: {acc:.4f}   Macro-F1: {f1:.4f}")
    print(classification_report(y_test, pred, target_names=["normal", "fault"]))
    cm = confusion_matrix(y_test, pred)
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center")
    ax.set_xticks([0, 1], ["normal", "fault"])
    ax.set_yticks([0, 1], ["normal", "fault"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    return acc, f1


def predict_one(model, scaler, temperature, vibration, current):
    """Classify one reading. Returns (label, fault_probability)."""
    row = pd.DataFrame([[temperature, vibration, current]], columns=SENSOR_COLS)
    feats = extract_features(scaler.transform(row))
    proba = model.predict_proba(feats)[0]
    return int(proba.argmax()), float(proba[1])


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV with sensor columns + label column")
    ap.add_argument("--label-col", default="fault")
    ap.add_argument("--label-fraction", type=float, default=0.10,
                    help="fraction of TRAINING rows whose label is kept")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.data:
        df = pd.read_csv(args.data)
        y, X = df[args.label_col], df[SENSOR_COLS]
    else:
        log.info("No --data given: using synthetic data (not real measurements).")
        X, y = make_synthetic()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED)
    y_semi, _ = mask_labels(y_tr, args.label_fraction, SEED)
    log.info("train=%d (labelled=%d)  test=%d", len(y_tr), (y_semi != UNLABELLED).sum(), len(y_te))

    scaler, model = build_and_train(X_tr, y_semi)
    evaluate(model, scaler, X_te, y_te)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "columns": SENSOR_COLS},
                os.path.join(MODEL_DIR, "fault_model.joblib"))
    label, p = predict_one(model, scaler, 92, 1.7, 21)
    print(f"Demo reading [92 C, 1.7 mm/s, 21 A] -> {'FAULT' if label else 'normal'} (p_fault={p:.2f})")


if __name__ == "__main__":
    main()
