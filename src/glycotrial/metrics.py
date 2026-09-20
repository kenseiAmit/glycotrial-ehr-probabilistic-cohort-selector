"""Offline ROC-AUC, Precision, Recall, and Weighted F1 evaluators for probabilistic EHR predictions."""

import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney / trapezoidal ROC-AUC using pure NumPy."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1)
    n_pos = len(pos)
    n_neg = len(neg)
    return float((np.sum(ranks[y_true == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Return ROC-AUC, precision, recall, F1 for positive class, and weighted F1."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    prec1 = tp / (tp + fp) if (tp + fp) else 0.0
    rec1 = tp / (tp + fn) if (tp + fn) else 0.0
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1) if (prec1 + rec1) else 0.0

    prec0 = tn / (tn + fn) if (tn + fn) else 0.0
    rec0 = tn / (tn + fp) if (tn + fp) else 0.0
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if (prec0 + rec0) else 0.0

    n = len(y_true)
    weighted_f1 = (np.sum(y_true == 1) * f1_1 + np.sum(y_true == 0) * f1_0) / n
    return {
        "roc_auc": round(compute_roc_auc(y_true, y_score), 4),
        "precision_include": round(prec1, 4),
        "recall_include": round(rec1, 4),
        "f1_include": round(f1_1, 4),
        "weighted_f1": round(float(weighted_f1), 4),
    }
