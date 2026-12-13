# -*- coding: utf-8 -*-
"""Accuracy metrics, implemented to match the conventions used by
``scikit-learn`` / ``statsmodels`` so that published comparison tables are
comparable digit-for-digit (see ``docs/validation.md``).

No dependency on scikit-learn: these are twelve lines of numpy each, and the
plugin must work when scikit-learn is absent.
"""

from __future__ import annotations

import numpy as np


def _clean(y_true, y_pred):
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError("length mismatch: %d vs %d" % (a.size, b.size))
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def regression_metrics(y_true, y_pred):
    """RMSE / MAE / R² / bias / Pearson r. ``NaN`` when undefined."""
    a, b = _clean(y_true, y_pred)
    n = int(a.size)
    out = {
        "n": n,
        "rmse": float("nan"),
        "mae": float("nan"),
        "r2": float("nan"),
        "bias": float("nan"),
        "pearson": float("nan"),
    }
    if n == 0:
        return out
    err = b - a
    out["rmse"] = float(np.sqrt(np.mean(err ** 2)))
    out["mae"] = float(np.mean(np.abs(err)))
    out["bias"] = float(np.mean(err))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    if n > 1 and ss_tot > 0:
        out["r2"] = float(1.0 - np.sum(err ** 2) / ss_tot)
    if n > 1 and a.std() > 0 and b.std() > 0:
        out["pearson"] = float(np.corrcoef(a, b)[0, 1])
    return out


def confusion_matrix(y_true, y_pred, labels):
    labels = list(labels)
    index = {v: i for i, v in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    return cm


def kappa_from_confusion(cm):
    """Cohen's kappa. Returns ``NaN`` when expected agreement is 1."""
    cm = np.asarray(cm, dtype=np.float64)
    total = cm.sum()
    if total <= 0:
        return float("nan")
    po = np.trace(cm) / total
    pe = float(np.sum(cm.sum(axis=0) * cm.sum(axis=1)) / (total * total))
    if abs(1.0 - pe) < 1e-15:
        return float("nan")
    return float((po - pe) / (1.0 - pe))


def _valid_mask(arr):
    """Rows that carry a usable label — works for numbers *and* text labels.

    0.1.2 did ``arr.astype(float)`` unconditionally, so
    ``classification_metrics(["a","b"], ...)`` raised
    ``ValueError: could not convert string to float`` even though the function
    advertises a ``labels`` argument and the algorithms pass class names around.
    """
    arr = np.asarray(arr).ravel()
    if arr.dtype.kind in "OUS":          # text / object / bytes
        return np.array([v is not None and str(v) != "" for v in arr], dtype=bool)
    try:
        return np.isfinite(arr.astype(np.float64))
    except (TypeError, ValueError):
        return np.ones(arr.size, dtype=bool)


def classification_metrics(y_true, y_pred, labels=None):
    """Overall accuracy, kappa, macro-F1, per-class F1."""
    a = np.asarray(y_true).ravel()
    b = np.asarray(y_pred).ravel()
    if a.size != b.size:
        raise ValueError("length mismatch: %d vs %d" % (a.size, b.size))
    ok = _valid_mask(a) & _valid_mask(b)
    a, b = a[ok], b[ok]
    if labels is None:
        labels = sorted(set(np.unique(a).tolist()) | set(np.unique(b).tolist()))
    labels = list(labels)
    cm = confusion_matrix(a, b, labels)
    total = cm.sum()
    out = {
        "n": int(total),
        "oa": float(np.trace(cm) / total) if total else float("nan"),
        "kappa": kappa_from_confusion(cm),
        "f1_macro": float("nan"),
        "f1": {},
        "classes": labels,
    }
    f1s = []
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1 = float(2 * tp / denom) if denom else 0.0
        out["f1"][lab] = f1
        f1s.append(f1)
    if f1s:
        out["f1_macro"] = float(np.mean(f1s))
    return out


def distance_to_nearest(idx_cols, vals_cols):
    """Small helper used by diagnostics: similarity of the nearest neighbour."""
    return np.asarray(vals_cols)[:, 0]


__all__ = [
    "regression_metrics",
    "classification_metrics",
    "confusion_matrix",
    "kappa_from_confusion",
]
