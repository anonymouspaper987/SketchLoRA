"""Run with: python tests/test_metrics.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evaluation"))
from metrics import auroc, ece, entropy, mutual_information, summary  # noqa: E402


def test_summary():
    p = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]])
    s = summary(p, np.array([0, 0, 0, 1]))
    assert np.isclose(s["acc"], 75.0)
    assert np.isclose(s["ece"], 5.0)  # confidence 0.80, accuracy 0.75
    assert np.isclose(s["nll"], -(3 * np.log(0.8) + np.log(0.2)) / 4)
    assert np.isclose(s["brier"], (3 * 0.08 + 1.28) / 4)


def test_perfect_calibration():
    assert np.isclose(ece(np.full(10, 0.7), np.array([1] * 7 + [0] * 3)), 0.0)


def test_uncertainty():
    assert np.isclose(entropy(np.array([0.5, 0.5])), np.log(2))
    same = np.array([[[0.9, 0.1]], [[0.9, 0.1]]])
    opposite = np.array([[[1.0, 0.0]], [[0.0, 1.0]]])
    assert np.isclose(mutual_information(same)[0], 0.0)
    assert np.isclose(mutual_information(opposite)[0], np.log(2))


def test_auroc():
    assert auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(name, "ok")
