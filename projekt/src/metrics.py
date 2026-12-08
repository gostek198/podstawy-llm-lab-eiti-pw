"""Metryki jakości (etap 4): accuracy, makro-F1, macierze pomyłek. Bez zależności od scikit-learn."""
from __future__ import annotations

import numpy as np

from src.data import LABEL_NAMES

N_CLASSES = len(LABEL_NAMES)


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true, y_pred, n_classes: int = N_CLASSES) -> np.ndarray:
    """cm[prawdziwa, przewidziana] = liczba przypadków."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def f1_per_class(y_true, y_pred, n_classes: int = N_CLASSES) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp   # przewidziano klasę c, a prawda była inna
    fn = cm.sum(axis=1) - tp   # prawda była c, a przewidziano inną
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(y_true, y_pred, n_classes: int = N_CLASSES) -> float:
    return float(f1_per_class(y_true, y_pred, n_classes).mean())


def softmax(scores) -> np.ndarray:
    """Softmax po wierszach (stabilny numerycznie)."""
    s = np.asarray(scores, dtype=np.float64)
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=1, keepdims=True)


def prob_confusion(y_true, probs, n_classes: int = N_CLASSES) -> np.ndarray:
    """Wiersz c = średni rozkład prawdopodobieństwa dla przykładów o prawdziwej klasie c."""
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    rows = []
    for c in range(n_classes):
        mask = y_true == c
        rows.append(probs[mask].mean(axis=0) if mask.any() else np.zeros(n_classes))
    return np.stack(rows)


def summarize(y_true, scores_sum, scores_mean) -> dict:
    """Wszystkie metryki z wyników 4 etykiet (główne: suma; kontrola: średnia po tokenach)."""
    y_true = np.asarray(y_true)
    pred_sum = np.argmax(scores_sum, axis=1)
    pred_mean = np.argmax(scores_mean, axis=1)
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, pred_sum),
        "macro_f1": macro_f1(y_true, pred_sum),
        "f1_per_class": dict(zip(LABEL_NAMES, f1_per_class(y_true, pred_sum).round(6).tolist())),
        "accuracy_mean_norm": accuracy(y_true, pred_mean),
        "macro_f1_mean_norm": macro_f1(y_true, pred_mean),
        "agreement_sum_vs_mean": float((pred_sum == pred_mean).mean()),
        "confusion": confusion_matrix(y_true, pred_sum).tolist(),
        "prob_confusion": prob_confusion(y_true, softmax(scores_sum)).round(6).tolist(),
    }