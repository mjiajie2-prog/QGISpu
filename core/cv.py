# -*- coding: utf-8 -*-
"""Cross-validation and sensitivity analysis.

The plugin's credibility rests on two claims that must be checkable:

1. the leave-one-out predictions agree with an independent implementation
   (``tools/benchmark_vs_pysal.py`` reproduces the PySAL/statsmodels numbers), and
2. the *choice* of similarity measure is reported, not hidden.

Point 2 is why :func:`sensitivity_grid` exists: instead of shipping one
tacit default, the plugin can enumerate kernels × metrics × ``k`` × bandwidth
in a few seconds (LOO on ``n`` samples is an ``n × n`` problem) and print the
accuracy surface. Reviewers ask for exactly this table.
"""

from __future__ import annotations

import itertools

import numpy as np

from .similarity import SimilaritySpec, top_k, weighted_predict, weighted_vote
from .metrics import classification_metrics, regression_metrics

WEAK = 1e-12

#: Peak budget for one row block of the ``block × n`` similarity matrix used by
#: leave-one-out. The old implementation materialised the full ``n × n`` matrix:
#: 1.8 GB at n=15 000, 6.4 GB at n=28 000, and an outright MemoryError above
#: that — measured at 5.2 GB peak for n=15 000 in the 0.1.2 stress run.
_LOO_BUDGET_BYTES = 64 * 1024 * 1024


def _row_block(n_rows, n_cols, budget_bytes=_LOO_BUDGET_BYTES):
    return int(max(64, budget_bytes // (8 * max(int(n_cols), 1) * 3)))


def loo_predictions(spec, X, y, target_type="continuous"):
    """Leave-one-out predictions using ``spec`` (a *copy* is fitted).

    Returns ``(pred, uncert, sim_max, k_used, fallback)``; ``k`` is clamped to
    ``n-1`` because a sample cannot be its own neighbour.

    ``fallback`` marks rows where the neighbourhood carried no weight at all —
    the compact-support kernels (``linear``, ``trapezoid``) do that whenever the
    bandwidth is smaller than the k-th neighbour distance. Those rows are filled
    with the mean (or majority class) of the *other* n-1 samples, which is what
    :class:`~geo3law.core.engine.ThirdLawModel` does for pixels; without it the
    two paths disagree and the sensitivity table reports artefacts as accuracy.

    The similarity matrix is built **row block by row block** and reduced to
    top-k immediately, so peak memory is ``block × n`` instead of ``n × n``.
    Each row is computed from exactly the same inputs as before, so the numbers
    are unchanged; only the allocation changed.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n = X.shape[0]
    if n < 3:
        raise ValueError("leave-one-out needs at least 3 samples 留一交叉验证至少需要 3 个样点")

    spec.fit(X)
    Z = spec.transform(X)
    k_used = int(min(max(1, spec.k), n - 1))
    block = _row_block(n, n)

    if target_type == "categorical":
        classes = np.unique(y)
        cidx = np.searchsorted(classes, y).astype(np.int64)
        counts = np.bincount(cidx, minlength=classes.size).astype(np.int64)
        other_counts = counts[None, :] - np.eye(classes.size, dtype=np.int64)[cidx]
        pred_code = np.empty(n, dtype=np.int64)
        unc = np.empty(n, dtype=np.float64)
        sim_max = np.empty(n, dtype=np.float64)
        fallback = np.empty(n, dtype=bool)
        for start in range(0, n, block):
            stop = min(start + block, n)
            S = spec.similarity(Z[start:stop], Z)
            S[np.arange(stop - start), np.arange(start, stop)] = -1.0
            idx, vals = top_k(S, k_used)
            vals = np.clip(vals, 0.0, 1.0)
            best, u, totals = weighted_vote(vals, cidx[idx], classes.size, spec.sharpness)
            fb = totals <= WEAK
            if fb.any():
                best = np.where(fb, other_counts[start:stop].argmax(axis=1), best)
                u = np.where(fb, 1.0, u)
            pred_code[start:stop] = best
            unc[start:stop] = u
            sim_max[start:stop] = vals[:, 0]
            fallback[start:stop] = fb
        return classes[pred_code], unc, sim_max, k_used, fallback

    other_mean = (y.sum() - y) / max(n - 1, 1)
    other_sq = (np.square(y).sum() - np.square(y)) / max(n - 1, 1)
    other_std = np.sqrt(np.maximum(other_sq - other_mean ** 2, 0.0))
    pred = np.empty(n, dtype=np.float64)
    unc = np.empty(n, dtype=np.float64)
    sim_max = np.empty(n, dtype=np.float64)
    fallback = np.empty(n, dtype=bool)
    for start in range(0, n, block):
        stop = min(start + block, n)
        S = spec.similarity(Z[start:stop], Z)
        S[np.arange(stop - start), np.arange(start, stop)] = -1.0
        idx, vals = top_k(S, k_used)
        vals = np.clip(vals, 0.0, 1.0)
        p, u, totals = weighted_predict(vals, y[idx], spec.sharpness)
        fb = totals <= WEAK
        if fb.any():
            p = np.where(fb, other_mean[start:stop], p)
            u = np.where(fb, other_std[start:stop], u)
        pred[start:stop] = p
        unc[start:stop] = u
        sim_max[start:stop] = vals[:, 0]
        fallback[start:stop] = fb
    return pred, unc, sim_max, k_used, fallback


def loo_cv(spec, X, y, target_type="continuous", labels=None):
    """Leave-one-out accuracy report."""
    pred, unc, sim_max, k_used, fallback = loo_predictions(spec, X, y, target_type)
    y = np.asarray(y, dtype=np.float64).ravel()
    if target_type == "categorical":
        m = classification_metrics(y, pred, labels=labels)
    else:
        m = regression_metrics(y, pred)
    m["k_used"] = k_used
    m["mean_sim_max"] = float(np.mean(sim_max))
    # Share of rows the neighbourhood could not explain. High values mean the
    # reported accuracy describes the fallback, not the similarity model.
    m["fallback_share"] = float(np.mean(fallback))
    return m, pred, unc, sim_max


def make_spec(base_kwargs, **overrides):
    kwargs = dict(base_kwargs)
    kwargs.update(overrides)
    return SimilaritySpec(**kwargs)


def sensitivity_grid(base_kwargs, X, y, target_type="continuous",
                     kernels=None, metrics=None, ks=None, bandwidth_factors=None,
                     families=None, aggregates=None, progress=None, should_stop=None):
    """Enumerate similarity configurations and score each with LOO.

    Returns a list of dict rows, sorted best-first. Every row is a complete,
    replayable configuration: the same tuple can be pasted back into the
    algorithm dialog or the parameter JSON.
    """
    base = dict(base_kwargs)
    families = families or [base.get("family", "kernel")]
    metrics = metrics or [base.get("metric", "euclidean")]
    kernels = kernels or [base.get("kernel", "gaussian")]
    ks = ks or [base.get("k", 12)]
    bandwidth_factors = bandwidth_factors or [base.get("bandwidth_factor", 1.0)]
    aggregates = aggregates or [base.get("aggregate", "weighted_mean")]

    combos = []
    for fam in families:
        fam_metrics = metrics if fam == "kernel" else [base.get("metric", "euclidean")]
        fam_aggs = aggregates if fam == "membership" else [base.get("aggregate", "weighted_mean")]
        for metric, kern, k, bw, agg in itertools.product(fam_metrics, kernels, ks, bandwidth_factors, fam_aggs):
            combos.append(dict(family=fam, metric=metric, kernel=kern, k=int(k),
                               bandwidth_factor=float(bw), aggregate=agg))

    rows = []
    total = max(len(combos), 1)
    for i, combo in enumerate(combos):
        if should_stop is not None and should_stop():
            break
        kwargs = dict(base)
        kwargs.update(combo)
        try:
            spec = SimilaritySpec(**kwargs)
            m, _pred, _unc, _smax = loo_cv(spec, X, y, target_type)
        except Exception as exc:  # keep the grid alive if one combo is degenerate
            rows.append(dict(combo, error=str(exc)))
            continue
        row = dict(combo)
        row.update({
            "rmse": m.get("rmse"),
            "mae": m.get("mae"),
            "r2": m.get("r2"),
            "bias": m.get("bias"),
            "oa": m.get("oa"),
            "kappa": m.get("kappa"),
            "f1_macro": m.get("f1_macro"),
            "n": m.get("n"),
            "fallback_share": m.get("fallback_share"),
            "bandwidth_effective": round(float(spec.h_), 6),
        })
        rows.append(row)
        if progress is not None:
            progress(int(100.0 * (i + 1) / total),
                     "敏感性分析 %d/%d (sensitivity %d/%d)" % (i + 1, total, i + 1, total))

    score_key = "oa" if target_type == "categorical" else "r2"
    def _score(r):
        v = r.get(score_key)
        return -1e9 if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    rows.sort(key=_score, reverse=True)
    return rows


__all__ = ["loo_cv", "loo_predictions", "sensitivity_grid", "make_spec"]
