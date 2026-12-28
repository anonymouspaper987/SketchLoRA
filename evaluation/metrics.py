"""Metrics on class probabilities p of shape (rows, classes) and correct classes y of shape (rows,)."""
import numpy as np


def ece(confidence, correct, bins=15):
    """Expected calibration error in percent, with equal-width bins."""
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        inside = (confidence > low) & (confidence <= high)
        if inside.any():
            total += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return 100 * float(total)


def summary(p, y):
    """Accuracy and ECE in percent, negative log-likelihood and Brier score."""
    correct = (p.argmax(1) == y).astype(np.float64)
    one_hot = np.eye(p.shape[1])[y]
    return {
        "acc": 100 * float(correct.mean()),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
        "ece": ece(p.max(1), correct),
        "brier": float(((p - one_hot) ** 2).sum(1).mean()),
    }


def entropy(p):
    """Entropy of each prediction, in nats."""
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


def mutual_information(p_samples):
    """Entropy of the averaged prediction minus the average entropy; p_samples is (samples, rows, classes)."""
    return entropy(p_samples.mean(0)) - entropy(p_samples).mean(0)


def auroc(score, positive):
    """Probability that a positive row has a higher score than a negative one; ties count one half."""
    score, positive = np.asarray(score, dtype=np.float64), np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
