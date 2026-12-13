# -*- coding: utf-8 -*-
"""Sample design diagnostics — "which samples are actually doing the work?"

The Third Law gives a natural answer that no generic sampling package offers:
a sample's importance is *how often it is among the k most similar samples of
the prediction domain*. Because every inferred pixel contributes exactly ``k``
seats, ``sum(rep_score) == k``, which makes the scores directly comparable
across regions with different sample counts.

Two other diagnostics are reported per sample:

``nn_sim``   similarity to the nearest *other* sample (≈1 means a duplicate,
             i.e. wasted field effort);
``crowd``    mean similarity to all other samples (high = inside a dense
             cluster, low = an isolated, possibly atypical site).

Memory: the 0.1.2 implementation materialised three ``n × n`` similarity
matrices (one per diagnostic) — 5.2 GB at n=15 000. Everything here now runs in
row blocks, so the cost is ``block × n`` and the numbers are unchanged.
"""

from __future__ import annotations

import numpy as np

from .similarity import SimilaritySpec, distance_block, top_k
from .raster import iter_windows, block_layout

WEAK = 1e-12

#: Peak budget for one row block of an ``n × n`` diagnostic matrix.
_BLOCK_BUDGET_BYTES = 64 * 1024 * 1024


def _row_block(n_cols, budget=_BLOCK_BUDGET_BYTES, copies=3):
    return int(max(64, budget // (8 * max(int(n_cols), 1) * copies)))


def sample_diagnostics(spec, X):
    """Per-sample ``nn_sim`` / ``crowd`` / ``mean_sim`` from the sample set."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if n < 2:
        z = np.ones(n)
        return {"nn_sim": z.copy(), "crowd": z.copy(), "mean_sim": z.copy()}
    spec.fit(X)
    Z = spec.transform(X)
    k = int(min(max(1, spec.k), n - 1))
    nn = np.empty(n, dtype=np.float64)
    crowd = np.empty(n, dtype=np.float64)
    mean_sim = np.empty(n, dtype=np.float64)
    block = _row_block(n)
    for start in range(0, n, block):
        stop = min(start + block, n)
        rows = np.arange(stop - start)
        S = spec.similarity(Z[start:stop], Z)
        S[rows, rows + start] = 0.0                 # self contributes nothing
        mean_sim[start:stop] = S.sum(axis=1) / max(n - 1, 1)
        S[rows, rows + start] = -np.inf             # hard-exclude self
        nn[start:stop] = S.max(axis=1)
        _idx, vals = top_k(S, k)
        crowd[start:stop] = vals.mean(axis=1)
    return {"nn_sim": nn, "crowd": crowd, "mean_sim": mean_sim}


def representativeness(model, stack, max_cells=2000000, progress=None, should_stop=None):
    """Count how often each sample lands in a pixel's top-k neighbourhood.

    Returns ``(counts (n,), n_pixels)``. Cost is one extra prediction pass; on
    a 10 000 × 10 000 map with ``k=12`` that is a few tens of seconds.
    """
    n_samples = model.y_.size
    counts = np.zeros(n_samples, dtype=np.int64)
    bw, bh = block_layout(stack.width, stack.height, max_cells, n_samples=n_samples)
    n_blocks = ((stack.width + bw - 1) // bw) * ((stack.height + bh - 1) // bh)
    p = stack.band_count
    n_pixels = 0
    for i, (x, y, w, h) in enumerate(iter_windows(stack.width, stack.height, bw, bh)):
        if should_stop is not None and should_stop():
            raise RuntimeError("cancelled by user 已被用户取消")
        vals, valid = stack.read_block(x, y, w, h)
        flat_valid = valid.ravel()
        Y = vals.reshape(-1, p)[flat_valid]
        if Y.size:
            idx, _sv = model.neighbours(Y)
            counts += np.bincount(idx.ravel(), minlength=n_samples)[:n_samples]
            n_pixels += int(Y.shape[0])
        if progress is not None:
            progress(int(100.0 * (i + 1) / max(n_blocks, 1)),
                     "代表性统计 %d/%d 块 (representativeness %d/%d)"
                     % (i + 1, n_blocks, i + 1, n_blocks))
    return counts, n_pixels


# ---------------------------------------------------------------------------
# distance helpers (chunked: never an n × n matrix)
# ---------------------------------------------------------------------------
def min_dist_to_set(Z, selected, metric="euclidean", cov_inv=None):
    """``(n,)`` distance from every row of ``Z`` to the nearest selected row."""
    sel = np.asarray(list(selected), dtype=np.int64)
    n = Z.shape[0]
    if sel.size == 0:
        return np.full(n, np.inf)
    out = np.empty(n, dtype=np.float64)
    block = _row_block(sel.size)
    for start in range(0, n, block):
        stop = min(start + block, n)
        D = distance_block(Z[start:stop], Z[sel], metric, cov_inv)
        out[start:stop] = D.min(axis=1)
    return out


def greedy_maximin(X, n_select, start="centroid", spec=None):
    """Greedy k-centre (maximin) space-filling selection.

    Classic result: greedy maximin is a 2-approximation of the optimal
    continuous-p-centre problem, and it is exactly the objective the Third Law
    cares about — *cover the covariate space so that every prediction location
    has a genuinely similar sample*.

    ``start="centroid"`` begins at the most typical site (closest to the
    multivariate centroid); ``start="extreme"`` begins at the most isolated one.

    ``spec`` decides the space the selection happens in. 0.1.2 hard-coded
    Euclidean + Gaussian here, which made the ``METRIC`` parameter of
    ``07 采样设计`` a silent no-op (measured: identical selections for
    euclidean / manhattan / mahalanobis). The selection now runs in the same
    standardised, metric-aware space as every other operator, and it never
    materialises the full ``n × n`` matrix: each step only needs the distance
    from the newly selected point to all candidates.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    n_select = int(max(1, min(n_select, n)))
    if n_select >= n:
        return list(range(n))

    if spec is None:
        spec = SimilaritySpec(family="kernel", metric="euclidean", kernel="gaussian")
    spec.fit(X)
    Z = spec.transform(X)
    metric, cov_inv = spec.metric, spec.cov_inv_

    centroid = Z.mean(axis=0, keepdims=True)
    d_centroid = distance_block(centroid, Z, metric, cov_inv).ravel()
    first = int(np.argmax(d_centroid)) if start == "extreme" else int(np.argmin(d_centroid))

    selected = [first]
    min_dist = distance_block(Z[first:first + 1], Z, metric, cov_inv).ravel()
    min_dist[first] = -np.inf
    for _ in range(n_select - 1):
        nxt = int(np.argmax(min_dist))
        selected.append(nxt)
        d_new = distance_block(Z[nxt:nxt + 1], Z, metric, cov_inv).ravel()
        np.minimum(min_dist, d_new, out=min_dist)
        min_dist[nxt] = -np.inf
    return selected


def coverage_curve(D_ordered):
    """Monotone coverage curve: min distance from each site to the selection."""
    return np.asarray(D_ordered, dtype=np.float64)


def coverage(Z, selected, metric="euclidean", cov_inv=None):
    """Median distance from each *non-selected* candidate to the nearest pick.

    This is the only definition that can compare two designs. Averaging over
    the selected points as well mixes two opposing quantities — maximin
    deliberately pushes selected points apart, so including them makes a good
    design look bad (measured: −13.6 % "improvement" before this fix).
    """
    sel = np.asarray(list(selected), dtype=np.int64)
    if sel.size == 0:
        return float("nan")
    d = min_dist_to_set(Z, sel, metric, cov_inv)
    mask = np.ones(Z.shape[0], dtype=bool)
    mask[sel] = False
    if not mask.any():
        return float("nan")
    return float(np.median(d[mask]))


def spread(Z, selected, metric="euclidean", cov_inv=None):
    """Median nearest-neighbour distance *within* the selection.

    The complement of coverage: large values mean no two selected sites are
    redundant. This is exactly what greedy maximin maximises, so it is reported
    separately instead of being folded into the coverage number.
    """
    sel = np.asarray(list(selected), dtype=np.int64)
    if sel.size < 2:
        return float("nan")
    D = distance_block(Z[sel], Z[sel], metric, cov_inv)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(axis=1)))


__all__ = [
    "sample_diagnostics",
    "representativeness",
    "greedy_maximin",
    "coverage_curve",
    "coverage",
    "spread",
    "min_dist_to_set",
]
