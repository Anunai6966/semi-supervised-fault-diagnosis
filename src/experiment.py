"""Label-efficiency experiment: supervised baseline vs. semi-supervised methods.

All models see the SAME training rows; only the supervised baseline ignores the
unlabelled ones. Evaluated on a held-out test set, over several label
fractions and random seeds.

Methods
  supervised     RandomForest on labelled rows only (the fair baseline)
  self-training  SelfTrainingClassifier(RandomForest), threshold 0.9
  label-spread   LabelSpreading (graph-based, kNN kernel)
  co-training    two RandomForests on different feature views

Run:  python src/experiment.py                                  (synthetic)
      python src/experiment.py --data data/sensors.csv --label-col fault
      python src/experiment.py --quick                          (fast smoke test)
"""
import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (SENSOR_COLS, CoTrainingClassifier, extract_features,  # noqa: E402
                    make_synthetic, mask_labels)

FRACTIONS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
SEEDS = range(10)
METHODS = ["supervised", "self-training", "label-spreading", "co-training"]


def make_models(seed):
    """Fresh, identically-configured models for one run."""
    rf = lambda: RandomForestClassifier(n_estimators=100, random_state=seed)  # noqa: E731
    return {
        "self-training": SelfTrainingClassifier(rf(), threshold=0.9),
        "label-spreading": LabelSpreading(kernel="knn", n_neighbors=10, max_iter=100),
        "co-training": CoTrainingClassifier(view1=[0, 3], view2=[1, 2, 5],
                                            base=rf(), random_state=seed),
    }


def run_once(X, y, fraction, seed):
    """One split/seed/fraction. Returns a list of result rows."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed)
    scaler = StandardScaler().fit(X_tr)           # fit on features only: no label leakage
    F_tr = extract_features(scaler.transform(X_tr))
    F_te = extract_features(scaler.transform(X_te))
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    y_semi, lab_idx = mask_labels(y_tr, fraction, seed)

    sup = RandomForestClassifier(n_estimators=100, random_state=seed)
    sup.fit(F_tr[lab_idx], y_tr[lab_idx])
    fitted = {"supervised": sup}
    for name, model in make_models(seed).items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(F_tr, y_semi)
        fitted[name] = model

    return [{"model": name, "label_fraction": fraction, "seed": seed,
             "n_labelled": len(lab_idx),
             "accuracy": accuracy_score(y_te, m.predict(F_te)),
             "f1": f1_score(y_te, m.predict(F_te), average="macro")}
            for name, m in fitted.items()]


def paired_gain(results):
    """Mean F1 gain of each semi-supervised method over the supervised baseline,
    computed per seed (paired), with std and the number of seeds where it won."""
    piv = results.pivot_table(index=["label_fraction", "seed"], columns="model", values="f1")
    rows = []
    for frac in sorted(piv.index.get_level_values(0).unique()):
        sub = piv.loc[frac]
        for m in METHODS[1:]:
            d = sub[m] - sub["supervised"]
            rows.append({"label_fraction": frac, "method": m,
                         "mean_gain_f1": d.mean(), "std": d.std(),
                         "wins": f"{(d > 0).sum()}/{len(d)}"})
    return pd.DataFrame(rows).round(3)


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--label-col", default="fault")
    ap.add_argument("--quick", action="store_true", help="2 seeds, 3 fractions")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    fractions = [0.02, 0.10, 0.50] if args.quick else FRACTIONS
    seeds = range(2) if args.quick else SEEDS

    if args.data:
        df = pd.read_csv(args.data)
        y, X = df[args.label_col], df[SENSOR_COLS]
    else:
        X, y = make_synthetic()

    results = pd.DataFrame([r for f in fractions for s in seeds
                            for r in run_once(X, y, f, s)])
    os.makedirs(args.out, exist_ok=True)
    results.to_csv(os.path.join(args.out, "results_raw.csv"), index=False)

    summary = (results.groupby(["label_fraction", "model"])[["accuracy", "f1"]]
               .agg(["mean", "std"]).round(3))
    gains = paired_gain(results)
    summary.to_csv(os.path.join(args.out, "summary.csv"))
    gains.to_csv(os.path.join(args.out, "paired_gain_vs_supervised.csv"), index=False)
    pd.set_option("display.width", 140)
    print(summary.to_string()); print(); print(gains.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in METHODS:
        g = results[results.model == name].groupby("label_fraction")["f1"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=name)
    ax.set_xscale("log")
    ax.set_xticks(fractions, [f"{f:.0%}" for f in fractions])
    ax.set_xlabel("Fraction of training rows that are labelled")
    ax.set_ylabel(f"Macro F1 on test set (mean ± std, {len(list(seeds))} seeds)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(args.out, "label_efficiency.png"), dpi=150)


if __name__ == "__main__":
    main()
