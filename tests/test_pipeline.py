"""Smoke tests: run with `pytest -q`."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import UNLABELLED, extract_features, make_synthetic, mask_labels, CoTrainingClassifier


def test_synthetic_shape_and_classes():
    X, y = make_synthetic(500)
    assert X.shape == (500, 3) and set(y) == {0, 1}


def test_mask_labels_keeps_both_classes_and_fraction():
    _, y = make_synthetic(1000)
    y_semi, idx = mask_labels(y, 0.05, seed=0)
    assert (y_semi != UNLABELLED).sum() == len(idx) == 50
    assert set(y_semi[idx]) == {0, 1}
    assert (y_semi[idx] == y.to_numpy()[idx]).all()


def test_features_width():
    assert extract_features(np.zeros((4, 3))).shape == (4, 6)


def test_cotraining_predicts_valid_labels():
    X, y = make_synthetic(600)
    F = extract_features((X - X.mean()) / X.std())
    y_semi, _ = mask_labels(y, 0.1, 0)
    pred = CoTrainingClassifier([0, 3], [1, 2, 5]).fit(F, y_semi).predict(F)
    assert set(pred) <= {0, 1}
