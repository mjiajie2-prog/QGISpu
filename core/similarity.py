# -*- coding: utf-8 -*-
"""Similarity measures for the Third Law of Geography.

Zhu A-Xing et al. (2018) formulate the third law as: *the more similar the
geographic configuration, the more similar the attribute value*. Operationally
that needs three ingredients, and this module isolates them so they can be
swapped and stress-tested:

1. **Covariate space** — the ``p`` layers that describe "geographic
   configuration", standardised with statistics taken from the *samples*
   (never from the whole raster, otherwise the model leaks the prediction
   domain and is no longer reproducible from the sample table alone).
2. **Similarity measure** — either a radial kernel over a global distance
   (``family="kernel"``) or per-variable fuzzy membership degrees aggregated
   with weights (``family="membership"``, the formulation of the original
   paper). See :mod:`docs/methods` for why this choice is not innocent.
3. **Local inference** — similarity-weighted aggregation inside the ``k`` most
   similar samples, plus reliability diagnostics.

Everything here is pure ``numpy``: it must be importable and unit-testable
without QGIS (see ``tests/test_core.py``).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12
_MIN_STD = 1e-9

#: Peak budget for the temporary ``row_chunk × n`` matrix used while estimating
#: the automatic bandwidth. Keeps ``fit()`` bounded for large sample tables.
_BANDWIDTH_BUDGET_BYTES = 96 * 1024 * 1024


METRIC_CHOICES = ("euclidean", "manhattan", "mahalanobis")
FAMILY_CHOICES = ("kernel", "membership")
KERNEL_CHOICES = ("gaussian", "exponential", "inverse", "linear", "trapezoid")
AGGREGATE_CHOICES = ("weighted_mean", "geometric_mean", "min")
WEIGHT_CHOICES = ("equal", "inverse_variance", "inverse_range")


# ---------------------------------------------------------------------------
# distance
# ---------------------------------------------------------------------------
def _finish_distance(d2, scale):
    """Clip negatives and kill cancellation noise so that ``d(x,x) == 0``.

    The ``|a|²+|b|²-2ab`` identity loses about one ulp of ``|a|²`` per squared
    distance; without this guard ``S(x,x)`` comes out as ``0.99999997`` for the
    exponential and linear kernels, which is numerically harmless but makes
    every downstream assertion (and every reviewer) suspicious. The threshold
    only removes values that are indistinguishable from zero anyway
    (``√(1e-13·|a|²) ≈ 3e-7`` standard deviations).

    ``scale`` may be a scalar (the maximum of the element-wise scale matrix) so
    that the guard costs no allocation.
    """
    np.maximum(d2, 0.0, out=d2)
    tol = 1e-13 * max(float(scale), 1.0)
    if np.any(d2 < tol):
        d2[d2 < tol] = 0.0
    return d2


def distance_block(A, B, metric="euclidean", cov_inv=None):
    """Pairwise distance between ``A (m,p)`` and ``B (n,p)`` → ``(m,n)``.

    Implemented with the ``|a|^2 + |b|^2 - 2ab`` expansion so that memory stays
    ``O(m*n)`` — a naive ``(m, n, p)`` broadcast would blow up on 10^7 pixels.
    All the work happens in :func:`squared_distance_block`; this wrapper only
    takes the square root, and handles ``manhattan`` (which is not a squared
    metric) itself.
    """
    if metric == "manhattan":
        A = np.ascontiguousarray(A, dtype=np.float64)
        B = np.ascontiguousarray(B, dtype=np.float64)
        if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
            raise ValueError("distance_block expects matching 2-D arrays")
        out = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)
        tmp = np.empty_like(out)
        for j in range(A.shape[1]):
            np.subtract(A[:, j][:, None], B[:, j][None, :], out=tmp)
            np.abs(tmp, out=tmp)
            if j == 0:
                out[:] = tmp
            else:
                out += tmp
        return out
    return np.sqrt(squared_distance_block(A, B, metric, cov_inv))


def squared_distance_block(A, B, metric="euclidean", cov_inv=None):
    """Pairwise **squared** distance ``(m,n)``.

    The expansion is applied **in place** on the product matrix: the naive form
    ``aa[:,None] + bb[None,:] - 2.0 * ab`` allocates two full ``m×n`` temporaries
    (one for ``2.0 * ab``), which triples peak memory exactly where it hurts. At
    10^6 pixels × 10^3 samples that is 8 GB of live matrix instead of 24 GB.

    Also useful on its own: ``d²`` already determines the neighbour ordering, so
    a caller may partition on it and take the square root of only the columns it
    kept. Nothing in the plugin does that yet — the gain was measured (1.6×) but
    rejected, because in the region where the kernel underflows to zero it picks
    a different (equally valid, but differently tie-broken) neighbourhood than
    the similarity path, which would make ``rep_score`` vary between code paths.

    ``manhattan`` is not expressible this way and raises; use
    :func:`distance_block`.
    """
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("distance_block expects 2-D arrays")
    if A.shape[1] != B.shape[1]:
        raise ValueError("covariate counts differ: %d vs %d" % (A.shape[1], B.shape[1]))

    if metric == "manhattan":
        # Not expressible as a single squared metric; use distance_block().
        raise ValueError("squared_distance_block does not support manhattan")

    if metric == "mahalanobis" and cov_inv is not None:
        aa = np.einsum("ij,jk,ik->i", A, cov_inv, A, optimize=True)
        bb = np.einsum("ij,jk,ik->i", B, cov_inv, B, optimize=True)
        d2 = A @ cov_inv @ B.T
    else:
        aa = np.einsum("ij,ij->i", A, A)
        bb = np.einsum("ij,ij->i", B, B)
        d2 = A @ B.T

    d2 *= -2.0
    d2 += aa[:, None]
    d2 += bb[None, :]
    # Passed as a scalar on purpose: materialising the element-wise ``scale``
    # matrix would add another m×n allocation purely for a rounding tolerance.
    # ``aa.max() + bb.max()`` is the exact maximum of the element-wise scale, so
    # the clip is a (tiny) superset of the per-element one — it only removes
    # values that are indistinguishable from zero anyway.
    return _finish_distance(d2, float(aa.max() + bb.max()))


# ---------------------------------------------------------------------------
# kernels and membership functions
# ---------------------------------------------------------------------------
def kernel_from_distance(D, bandwidth, kernel="gaussian"):
    """Map a non-negative distance block to similarity in ``[0, 1]``."""
    h = float(bandwidth)
    if not np.isfinite(h) or h <= EPS:
        h = 1.0
    if kernel == "gaussian":
        return np.exp(-(D * D) / (2.0 * h * h))
    if kernel == "exponential":
        return np.exp(-D / h)
    if kernel == "inverse":
        r = D / h
        return 1.0 / (1.0 + r * r)
    if kernel == "linear":
        return np.clip(1.0 - D / h, 0.0, 1.0)
    if kernel == "trapezoid":
        r0 = 0.5 * h
        out = np.zeros_like(D)
        inner = D <= r0
        outer = (D > r0) & (D < h)
        out[inner] = 1.0
        out[outer] = (h - D[outer]) / max(h - r0, EPS)
        return out
    raise ValueError("unknown kernel: %r" % (kernel,))


def membership_1d(delta, sigma, kernel="gaussian"):
    """Fuzzy membership of one standardised covariate, ``delta >= 0``."""
    s = float(sigma)
    if not np.isfinite(s) or s <= EPS:
        s = 1.0
    if kernel == "gaussian":
        return np.exp(-(delta * delta) / (2.0 * s * s))
    if kernel == "exponential":
        return np.exp(-delta / s)
    if kernel == "inverse":
        r = delta / s
        return 1.0 / (1.0 + r * r)
    if kernel == "linear":
        return np.clip(1.0 - delta / s, 0.0, 1.0)
    if kernel == "trapezoid":
        r0 = 0.5 * s
        out = np.zeros_like(delta)
        inner = delta <= r0
        outer = (delta > r0) & (delta < s)
        out[inner] = 1.0
        out[outer] = (s - delta[outer]) / max(s - r0, EPS)
        return out
    raise ValueError("unknown kernel: %r" % (kernel,))


# ---------------------------------------------------------------------------
# the spec / fitted model
# ---------------------------------------------------------------------------
class SimilaritySpec:
    """Declarative similarity configuration; ``fit`` turns it into a model.

    Parameters
    ----------
    family : ``"kernel"`` | ``"membership"``
    metric : ``"euclidean"`` | ``"manhattan"`` | ``"mahalanobis"``
        Only used when ``family="kernel"`` (a global distance can be rotated by
        the covariance; a per-variable membership cannot).
    kernel : one of :data:`KERNEL_CHOICES`
        Radial kernel, or the per-variable membership function.
    k : int
        Neighbourhood size; the prediction is built from the ``k`` most similar
        samples. ``k=n`` degrades to a global similarity-weighted mean.
    bandwidth_factor : float
        Multiplier on the automatic bandwidth. ``1.0`` ≈ median distance to the
        k-th nearest sample (kernel family) or one standard deviation per
        covariate (membership family).
    sharpness : float
        Exponent ``p`` applied to similarity before normalising the weights.
        ``p=1`` linear, ``p>1`` sharpens towards nearest-neighbour.
    bandwidth : float | None
        Absolute bandwidth override (kernel family only).
    """

    def __init__(
        self,
        family="kernel",
        metric="euclidean",
        kernel="gaussian",
        k=12,
        bandwidth_factor=1.0,
        sharpness=1.0,
        aggregate="weighted_mean",
        weight_mode="equal",
        bandwidth=None,
        weights=None,
    ):
        if family not in FAMILY_CHOICES:
            raise ValueError("unknown family: %r" % (family,))
        if metric not in METRIC_CHOICES:
            raise ValueError("unknown metric: %r" % (metric,))
        if kernel not in KERNEL_CHOICES:
            raise ValueError("unknown kernel: %r" % (kernel,))
        if aggregate not in AGGREGATE_CHOICES:
            raise ValueError("unknown aggregate: %r" % (aggregate,))
        if weight_mode not in WEIGHT_CHOICES:
            raise ValueError("unknown weight mode: %r" % (weight_mode,))

        self.family = family
        self.metric = metric
        self.kernel = kernel
        self.k = int(max(1, k))
        self.bandwidth_factor = float(bandwidth_factor)
        self.sharpness = float(sharpness)
        self.aggregate = aggregate
        self.weight_mode = weight_mode
        self.bandwidth = None if bandwidth in (None, 0) else float(bandwidth)
        self.user_weights = None if weights is None else np.asarray(weights, float)

        # fitted state
        self.fitted = False
        self.mean_ = None
        self.std_ = None
        self.sigma_ = None
        self.h_ = None
        self.cov_inv_ = None
        self.w_ = None
        self.n_features_ = None
        self.n_samples_ = None

    # -- fitting ----------------------------------------------------------
    def fit(self, X):
        """Learn standardisation, bandwidth and weights from sample covariates."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("fit expects a 2-D array of sample covariates")
        if X.shape[0] < 1:
            raise ValueError("at least one sample is required")

        self.n_samples_, self.n_features_ = X.shape
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std < _MIN_STD, 1.0, std)

        Z = self.transform(X)

        # covariance for Mahalanobis (ridge-stabilised pseudo-inverse)
        if self.metric == "mahalanobis" and Z.shape[1] >= 1:
            cov = np.cov(Z, rowvar=False)
            cov = np.atleast_2d(cov)
            ridge = 1e-6 * max(np.trace(cov) / max(cov.shape[0], 1), 1.0)
            self.cov_inv_ = np.linalg.pinv(cov + ridge * np.eye(cov.shape[0]))
        else:
            self.cov_inv_ = None

        # per-variable membership bandwidth, in standardised units
        self.sigma_ = np.full(self.n_features_, max(self.bandwidth_factor, EPS))
        if self.weight_mode == "inverse_variance":
            var = X.var(axis=0)
            w = 1.0 / np.where(var < _MIN_STD, 1.0, var)
            self.w_ = w / w.sum()
        elif self.weight_mode == "inverse_range":
            rng = X.max(axis=0) - X.min(axis=0)
            w = 1.0 / np.where(rng < _MIN_STD, 1.0, rng)
            self.w_ = w / w.sum()
        elif self.user_weights is not None and len(self.user_weights) == self.n_features_:
            w = np.clip(np.asarray(self.user_weights, float), 0, None)
            if w.sum() <= EPS:
                w = np.ones(self.n_features_)
            self.w_ = w / w.sum()
        else:
            self.w_ = np.full(self.n_features_, 1.0 / max(self.n_features_, 1))

        if self.bandwidth is not None:
            self.h_ = self.bandwidth
        else:
            self.h_ = self._auto_bandwidth(Z)

        self.fitted = True
        return self

    def _auto_bandwidth(self, Z):
        """Median distance to the k-th nearest *sample* — density adaptive.

        A fixed bandwidth in the units of standardised covariates behaves very
        differently for a clustered sample than for a spread one; anchoring on
        the k-th neighbour distance keeps ``k`` meaningful across regions.

        Computed in row chunks: the full ``n×n`` matrix is 8·n² bytes, i.e.
        3.2 GB at n=20 000, and this runs on *every* ``fit()`` — including the
        ones triggered by a prediction with a large sample table. The result is
        identical to the one-shot computation (same rows, same partition).
        """
        n = Z.shape[0]
        if n < 3:
            return max(float(np.sqrt(Z.shape[1])), 1.0)
        kk = min(max(2, self.k), n - 1)
        chunk = int(max(256, _BANDWIDTH_BUDGET_BYTES // (8 * n)))
        kth = np.empty(n, dtype=np.float64)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            D = distance_block(Z[start:stop], Z, self.metric, self.cov_inv_)
            # self-distance is already 0, but for k>1 the excluded row must not
            # compete with its own near-duplicates: mark it as +inf.
            D[np.arange(stop - start), np.arange(start, stop)] = np.inf
            kth[start:stop] = np.partition(D, kk - 1, axis=1)[:, kk - 1]
        kth = kth[np.isfinite(kth)]
        h = float(np.median(kth)) if kth.size else 1.0
        if not np.isfinite(h) or h <= EPS:
            h = 1.0
        return max(h * self.bandwidth_factor, 1e-6)

    # -- transform --------------------------------------------------------
    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("SimilaritySpec.transform called before fit()")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    # -- similarity -------------------------------------------------------
    def similarity(self, A, B):
        """Similarity block ``(m,n)`` between standardised covariates."""
        A = np.ascontiguousarray(A, dtype=np.float64)
        B = np.ascontiguousarray(B, dtype=np.float64)
        m = A.shape[0]
        n = B.shape[0]
        if m == 0 or n == 0:
            return np.zeros((m, n), dtype=np.float64)

        if self.family == "kernel":
            D = distance_block(A, B, self.metric, self.cov_inv_)
            return np.clip(kernel_from_distance(D, self.h_, self.kernel), 0.0, 1.0)

        # membership family: accumulate without materialising (m, n, p)
        if self.aggregate == "min":
            S = np.ones((m, n), dtype=np.float64)
        elif self.aggregate == "geometric_mean":
            S = np.zeros((m, n), dtype=np.float64)
        else:
            S = np.zeros((m, n), dtype=np.float64)

        wsum = 0.0
        for j in range(A.shape[1]):
            delta = np.abs(A[:, j][:, None] - B[:, j][None, :])
            mu = membership_1d(delta, self.sigma_[j], self.kernel)
            wj = float(self.w_[j])
            if j == 0 and self.aggregate == "min":
                S = mu
                continue
            if self.aggregate == "min":
                np.minimum(S, mu, out=S)
            elif self.aggregate == "geometric_mean":
                S += wj * np.log(np.clip(mu, EPS, 1.0))
            else:
                S += wj * mu
            wsum += wj

        if self.aggregate == "min":
            return np.clip(S, 0.0, 1.0)
        if self.aggregate == "geometric_mean":
            return np.clip(np.exp(S / max(wsum, EPS)), 0.0, 1.0)
        return np.clip(S / max(wsum, EPS), 0.0, 1.0)

    # -- reporting --------------------------------------------------------
    def describe(self):
        d = {
            "family": self.family,
            "metric": self.metric,
            "kernel": self.kernel,
            "aggregate": self.aggregate,
            "weight_mode": self.weight_mode,
            "k": self.k,
            "sharpness": self.sharpness,
            "bandwidth_factor": self.bandwidth_factor,
            "bandwidth_effective": None if self.h_ is None else round(float(self.h_), 6),
            "n_samples": self.n_samples_,
            "n_covariates": self.n_features_,
        }
        if self.w_ is not None:
            d["weights"] = [round(float(x), 6) for x in np.asarray(self.w_).ravel()]
        return d


# ---------------------------------------------------------------------------
# top-k selection and local inference
# ---------------------------------------------------------------------------
def _tied_rows(S, cand_vals, n):
    """Rows whose k-th value ties with at least one entry outside the candidates.

    ``argpartition`` guarantees *which value* is the k-th, not *which columns*
    realise it. When the k-th value occurs more often than the number of
    candidate slots holding it, the returned neighbour set is decided by
    introselect — a different numpy build (or a different SIMD kernel) may pick
    another equally valid set, and the prediction changes. The scan below is
    the cheap part: one comparison pass, chunked so the boolean temporary stays
    a few MB even on a 10^7-pixel map.
    """
    vmin = cand_vals.min(axis=1)
    n_cand_eq = np.count_nonzero(cand_vals == vmin[:, None], axis=1)
    n_all_eq = np.empty(S.shape[0], dtype=np.int64)
    rows_per_chunk = max(1, int(4_000_000 // max(int(n), 1)))
    for start in range(0, S.shape[0], rows_per_chunk):
        stop = min(start + rows_per_chunk, S.shape[0])
        n_all_eq[start:stop] = np.count_nonzero(
            S[start:stop] == vmin[start:stop, None], axis=1)
    return n_all_eq > n_cand_eq


def top_k(S, k):
    """Return ``(idx, vals)`` for the ``k`` largest entries of each row.

    ``argpartition`` keeps this ``O(n)`` per row instead of a full sort, and the
    whole pipeline never holds an ``m × n`` matrix for more than one block.

    Ties are resolved by **column index**, and that has to hold for the *set*,
    not just for the order inside the candidate set: exact ties are routine
    (duplicate sample coordinates mean two rows with identical covariates and
    different targets), and ``argpartition`` is free to return any ``k`` of the
    tied columns. Version 0.1.2 sorted only the returned candidates, which made
    the rule true for the order and false for the selection — a brute-force run
    against a loop reference found the documented rule violated in 81 % of
    random tie patterns, and a prediction differing by up to 3.7 in the target
    unit. Rows whose k-th value ties outside the candidate set are therefore
    re-selected exactly, with ``lexsort`` over the full row; rows without such
    a tie keep the cheap path. On continuous similarity fields exact ties are
    rare, so the extra comparison pass is the only cost.
    """
    S = np.asarray(S, dtype=np.float64)
    if S.ndim == 1:
        S = S[None, :]
    m, n = S.shape
    if n == 0:
        return np.zeros((m, 0), dtype=np.int64), np.zeros((m, 0), dtype=np.float64)
    k = int(min(max(1, int(k)), n))
    if k >= n:
        cand = np.broadcast_to(np.arange(n, dtype=np.int64), (m, n))
    else:
        cand = np.argpartition(S, n - k, axis=1)[:, n - k:]
    cand_vals = np.take_along_axis(S, cand, axis=1)
    order = np.lexsort((cand, -cand_vals), axis=1)[:, :k]
    idx = np.take_along_axis(cand, order, axis=1).astype(np.int64, copy=False)
    vals = np.take_along_axis(S, idx, axis=1)

    if k < n:
        tied = _tied_rows(S, cand_vals, n)
        if tied.any():
            rows = np.flatnonzero(tied)
            sub = S[rows]
            full = np.lexsort((np.broadcast_to(np.arange(n, dtype=np.int64),
                                              (rows.size, n)), -sub), axis=1)[:, :k]
            idx[rows] = full
            vals[rows] = np.take_along_axis(sub, full, axis=1)
    return idx, vals


def _sharpened_weights(S_top, sharpness):
    """``S**p`` with a fast path for the overwhelmingly common ``p == 1``.

    ``np.power`` on a 10^7-element array costs a full transcendental pass;
    ``p = 1`` just hands the (already non-negative) similarities back.
    """
    p = max(float(sharpness), 0.0)
    if p == 1.0:
        return np.clip(S_top, 0.0, None)
    return np.power(np.clip(S_top, 0.0, None), p)


def weighted_predict(S_top, y_top, sharpness=1.0):
    """Similarity-weighted continuous prediction + local dispersion.

    Returns ``(pred, uncert, weight_sum)``. Rows whose weights all underflow
    (i.e. the pixel sits outside the sample domain) get ``weight_sum == 0`` so
    the caller can decide whether to fall back or to mask.
    """
    S_top = np.asarray(S_top, dtype=np.float64)
    y_top = np.asarray(y_top, dtype=np.float64)
    w = _sharpened_weights(S_top, sharpness)
    wsum = w.sum(axis=1)
    safe = np.where(wsum > EPS, wsum, 1.0)
    w /= safe[:, None]
    pred = np.einsum("ij,ij->i", w, y_top)
    var = np.einsum("ij,ij->i", w, (y_top - pred[:, None]) ** 2)
    unc = np.sqrt(np.maximum(var, 0.0))
    return pred, unc, wsum


def weighted_vote(S_top, label_idx, n_classes, sharpness=1.0):
    """Similarity-weighted majority vote.

    ``label_idx`` are integer class indices in ``[0, n_classes)`` already mapped
    through the training label table, so the vote is a single ``bincount`` pass
    over the flattened ``(row, class)`` slots rather than a per-column
    ``np.add.at`` — the latter is an unbuffered scatter and was the slowest
    step of the classification path.
    """
    S_top = np.asarray(S_top, dtype=np.float64)
    label_idx = np.asarray(label_idx, dtype=np.int64)
    m, k = S_top.shape
    n_classes = max(int(n_classes), 1)
    w = _sharpened_weights(S_top, sharpness)
    slots = (np.arange(m, dtype=np.int64)[:, None] * n_classes) + label_idx
    votes = np.bincount(slots.ravel(), weights=w.ravel(),
                        minlength=m * n_classes).reshape(m, n_classes)
    totals = votes.sum(axis=1)
    best = votes.argmax(axis=1)
    best_w = votes[np.arange(m), best]
    share = np.where(totals > EPS, best_w / np.where(totals > EPS, totals, 1.0), 0.0)
    unc = 1.0 - share
    return best, unc, totals


__all__ = [
    "SimilaritySpec",
    "distance_block",
    "squared_distance_block",
    "kernel_from_distance",
    "membership_1d",
    "top_k",
    "weighted_predict",
    "weighted_vote",
    "METRIC_CHOICES",
    "FAMILY_CHOICES",
    "KERNEL_CHOICES",
    "AGGREGATE_CHOICES",
    "WEIGHT_CHOICES",
]
