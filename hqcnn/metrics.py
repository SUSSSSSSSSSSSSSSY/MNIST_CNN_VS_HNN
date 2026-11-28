"""Classification metrics and the statistics used in Section 8."""
import math

import numpy as np
import scipy.stats

Z95 = 1.959963984540054


def accuracy(y_true, y_pred) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, n_classes: int = 10) -> np.ndarray:
    """Rows are true classes, columns predicted classes."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def macro_f1(y_true, y_pred, n_classes: int = 10) -> float:
    """Mean F1 over the classes that occur in y_true or y_pred."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for c in sorted(set(y_true.tolist()) | set(y_pred.tolist())):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def per_class_accuracy(y_true, y_pred, n_classes: int = 10) -> list:
    """Recall per class; NaN for classes absent from y_true."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = []
    for c in range(n_classes):
        mask = y_true == c
        out.append(float(np.mean(y_pred[mask] == c)) if mask.any() else float("nan"))
    return out


def nll(probs, y_true) -> float:
    probs = np.asarray(probs, dtype=float)
    p = probs[np.arange(len(probs)), np.asarray(y_true, dtype=int)]
    return float(-np.mean(np.log(np.maximum(p, 1e-12))))


def ece(probs, y_true, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins (b/n, (b+1)/n]."""
    probs = np.asarray(probs, dtype=float)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(y_true)).astype(float)
    bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: b = a right & b wrong, c = a wrong & b right."""
    y_true = np.asarray(y_true)
    ca, cb = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    p = 1.0 if b + c == 0 else float(scipy.stats.binomtest(b, b + c, 0.5).pvalue)
    return {"b": b, "c": c, "p_value": p}


def paired_diff_ci(correct_a, correct_b, z: float = Z95) -> tuple:
    """Difference in accuracy (b - a) on the same items, with a normal-approximation CI."""
    ca, cb = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    n = len(ca)
    n01 = int(np.sum(~ca & cb))
    n10 = int(np.sum(ca & ~cb))
    diff = (n01 - n10) / n
    se = math.sqrt(max(n01 + n10 - (n01 - n10) ** 2 / n, 0.0)) / n
    return (diff, diff - z * se, diff + z * se)
