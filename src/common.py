"""Shared helpers: synthetic data, feature extraction, label masking, co-training."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

UNLABELLED = -1
SENSOR_COLS = ["temperature", "vibration", "current"]


def make_synthetic(n=3000, fault_rate=0.25, seed=0):
    """Synthetic sensor data (NOT real measurements). 0 = normal, 1 = fault.

    A hidden 'load' variable shifts all sensors, so normal-under-heavy-load and
    faulty-under-light-load overlap. This mimics changing operating conditions
    and keeps the task from being trivially easy.
    """
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fault_rate).astype(int)
    load = rng.uniform(0, 1, n)
    temperature = rng.normal(55 + 20 * load + 12 * y, 6, n)
    vibration = rng.normal(0.4 + 0.5 * load + 0.55 * y, 0.22, n)
    current = rng.normal(6 + 8 * load + 3.5 * y, 1.8, n)
    X = pd.DataFrame({"temperature": temperature, "vibration": vibration, "current": current})
    return X, pd.Series(y, name="fault")


def extract_features(X):
    """Raw sensors + simple per-row statistics (mean, std across sensors) + one interaction.

    X: 2-D array of *scaled* sensor values, columns in SENSOR_COLS order.
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    interaction = (X[:, 1] - X[:, 2]).reshape(-1, 1)
    return np.hstack([X, mean, std, interaction])


def mask_labels(y, fraction, seed):
    """Keep `fraction` of labels (stratified, min 10); the rest become -1.

    Returns (y_semi, labelled_index).
    """
    y = np.asarray(y)
    n_lab = min(len(y) - 1, max(10, int(round(fraction * len(y)))))
    lab_idx, _ = train_test_split(np.arange(len(y)), train_size=n_lab,
                                  stratify=y, random_state=seed)
    y_semi = np.full(len(y), UNLABELLED)
    y_semi[lab_idx] = y[lab_idx]
    return y_semi, lab_idx


class CoTrainingClassifier:
    """Minimal two-view co-training (Blum & Mitchell, 1998).

    Two random forests, each seeing a different subset of feature columns
    (a 'view'). Each round, each model pseudo-labels the unlabelled samples it
    is most confident about; those join the shared labelled pool.
    Prediction averages both models' probabilities.
    """

    def __init__(self, view1, view2, base=None, rounds=5, per_round=25,
                 threshold=0.9, random_state=0):
        self.view1, self.view2 = list(view1), list(view2)
        self.base = base if base is not None else RandomForestClassifier(
            n_estimators=100, random_state=random_state)
        self.rounds, self.per_round = rounds, per_round
        self.threshold, self.random_state = threshold, random_state

    def _fit_views(self, X, y):
        lab = y != UNLABELLED
        self.m1.fit(X[lab][:, self.view1], y[lab])
        self.m2.fit(X[lab][:, self.view2], y[lab])

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y).copy()
        self.m1, self.m2 = clone(self.base), clone(self.base)
        for _ in range(self.rounds):
            self._fit_views(X, y)
            unl = np.where(y == UNLABELLED)[0]
            if len(unl) == 0:
                break
            added = {}
            for model, view in ((self.m1, self.view1), (self.m2, self.view2)):
                proba = model.predict_proba(X[unl][:, view])
                conf = proba.max(axis=1)
                for j in np.argsort(-conf)[: self.per_round]:
                    if conf[j] >= self.threshold and unl[j] not in added:
                        added[unl[j]] = model.classes_[proba[j].argmax()]
            if not added:
                break
            for idx, lbl in added.items():
                y[idx] = lbl
        self._fit_views(X, y)
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        return (self.m1.predict_proba(X[:, self.view1]) +
                self.m2.predict_proba(X[:, self.view2])) / 2

    def predict(self, X):
        return self.m1.classes_[self.predict_proba(X).argmax(axis=1)]
