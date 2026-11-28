"""Métricas y utilidades."""
import numpy as np


def compute_iou(preds, targets, num_classes, ignore_index=-1):
    """
    preds, targets: np.ndarray (N, H, W) o (H, W) con IDs de clase.
    Devuelve array (num_classes,) con IoU por clase (nan si no aparece).
    """
    preds = preds.reshape(-1)
    targets = targets.reshape(-1)
    if ignore_index >= 0:
        m = targets != ignore_index
        preds, targets = preds[m], targets[m]
    ious = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        tp = np.sum((preds == c) & (targets == c))
        fp = np.sum((preds == c) & (targets != c))
        fn = np.sum((preds != c) & (targets == c))
        denom = tp + fp + fn
        if denom > 0:
            ious[c] = tp / denom
    return ious


def compute_miou(ious):
    valid = ious[~np.isnan(ious)]
    return float(valid.mean()) if len(valid) else 0.0


def confusion_matrix(preds, targets, num_classes):
    """Matriz de confusión (num_classes, num_classes). Filas=real, cols=pred."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets.reshape(-1), preds.reshape(-1)):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm