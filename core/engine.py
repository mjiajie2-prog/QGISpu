# -*- coding: utf-8 -*-
"""The inference engine: fit a similarity model, then map it over a raster.

Design notes
------------
* **Standardisation is learned from the samples only.** Using raster-wide
  statistics would leak information about the prediction domain into the
  weights, and would make the same sample table produce different results on
  different extents. That is the single most common silent mistake in
  similarity-based mapping.
* **Blocks, not the whole matrix.** For ``m`` pixels and ``n`` samples the
  similarity matrix is ``m × n``; peak memory would be
  ``8 * m * n`` bytes (80 GB for 1e7 px × 1e3 samples). We therefore read a
  window, compute ``window × n``, immediately reduce to top-``k``, and write.
  The result is bit-identical to the unchunked computation — asserted by
  ``selftest`` case ``block_equals_full``.
* **Reliability is a first-class output.** ``sim_max``, ``sim_mean``,
  ``uncert`` and ``extrap`` are produced by the same pass, because the
  Third-Law literature's main criticism is unfalsifiable extrapolation.
"""

from __future__ import annotations

import os

import numpy as np

from .similarity import (
    top_k,
    weighted_predict,
    weighted_vote,
)
from .raster import RasterWriter, block_layout, iter_windows

WEAK = 1e-12


def _require_finite(values, what, hint=""):
    """Reject non-finite model inputs instead of propagating them into a map.

    0.1.2 accepted ``NaN`` in the sample table or the target and produced a map
    whose ``pred`` band was entirely ``NaN`` with no error at all; a ``NULL``
    target was even worse (see ``qgis_io``). A silent ``NaN`` band looks like a
    rendering problem, not like a data problem, so it is worth an exception.
    """
    arr = np.asarray(values, dtype=np.float64)
    bad = int(np.count_nonzero(~np.isfinite(arr)))
    if bad:
        raise ValueError(
            "%s 含 %d 个非有限值 (NaN/Inf)，请先剔除或填补。"
            "%s contains %d non-finite values; mask or impute them first.%s"
            % (what, bad, what, bad, (" " + hint) if hint else "")
        )


def same_output_as_input(out_path, sources):
    """True when ``out_path`` points at one of the covariate files.

    ``GTiff`` ``Create()`` truncates an existing file. Writing the prediction
    over the covariate therefore destroys the input raster *and* produces a
    five-band file where the user expects their covariates — unrecoverable, and
    it happened in the 0.1.2 stress run (1.57 MB covariate → 2.8 KB output).
    """
    if not out_path:
        return False
    out = os.path.normcase(os.path.abspath(str(out_path)))
    for item in sources or []:
        path = item[0] if isinstance(item, (tuple, list)) else item
        src = os.path.normcase(os.path.abspath(str(path)))
        if out == src:
            return True
        try:
            if os.path.exists(out) and os.path.exists(src) and os.path.samefile(out, src):
                return True
        except OSError:
            pass
    return False


def _remove_partial(path):
    """Delete a half-written output after cancellation or an error.

    A truncated GeoTIFF is worse than no file: it opens, carries the right CRS
    and silently reports ``nodata`` for every block that was never computed.
    """
    try:
        if path and os.path.exists(str(path)):
            os.remove(str(path))
    except OSError:
        pass


class ThirdLawModel(object):
    """Fitted similarity model for one target variable.

    Parameters
    ----------
    spec : SimilaritySpec
    X : (n, p) raw covariate values at the samples
    y : (n,) target values (numeric; class codes for categorical targets)
    target_type : ``"continuous"`` | ``"categorical"``
    extrap_threshold : float
        ``sim_max`` below this flags a pixel as extrapolation. Default ``0.5``
        corresponds to "the nearest sample is less than half-similar", i.e. the
        kernel has decayed past its half-width.
    """

    def __init__(self, spec, X, y=None, target_type="continuous",
                 extrap_threshold=0.5, min_sim=1e-9):
        self.spec = spec
        self.target_type = target_type
        self.extrap_threshold = float(extrap_threshold)
        self.min_sim = float(min_sim)

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("covariates must be a 2-D array 协变量必须是二维数组")
        _require_finite(X, "样本协变量 (sample covariates)",
                        "check the covariate rasters at the sample locations")
        if y is None:
            # similarity-only model (algorithm 01): no target, no fallback value
            self.has_target = False
            y = np.zeros(X.shape[0], dtype=np.float64)
        else:
            self.has_target = True
            y = np.asarray(y, dtype=np.float64).ravel()
            _require_finite(y, "目标值 (target values)",
                            "NULL / NaN targets must be filtered before fitting")
        if X.shape[0] != y.size:
            raise ValueError("covariate rows != target values 样本数与目标值数不一致")
        if y.size < 1:
            raise ValueError("no samples 没有有效样点")

        self.spec.fit(X)
        self.X_raw_ = X
        self.Z_ = self.spec.transform(X)
        self.y_ = y

        if not self.has_target:
            self.target_type = "none"
            self.class_values_ = None
            self.class_index_ = None
            self.global_class_idx_ = None
            self.global_mean_ = 0.0
            self.global_std_ = 0.0
            self.global_pred_ = 0.0
        elif target_type == "categorical":
            self.class_values_ = np.unique(y)
            self.class_index_ = np.searchsorted(self.class_values_, y).astype(np.int64)
            counts = np.bincount(self.class_index_, minlength=self.class_values_.size)
            self.global_class_idx_ = int(np.argmax(counts))
            self.global_mean_ = float(self.class_values_[self.global_class_idx_])
            self.global_std_ = 1.0
            self.global_pred_ = self.global_mean_
        else:
            self.class_values_ = None
            self.class_index_ = None
            self.global_class_idx_ = None
            self.global_mean_ = float(np.mean(y))
            self.global_std_ = float(np.std(y)) or 0.0
            self.global_pred_ = self.global_mean_

    # -- introspection ----------------------------------------------------
    def info(self):
        d = self.spec.describe()
        d.update({
            "target_type": self.target_type,
            "extrap_threshold": self.extrap_threshold,
            "n_classes": 0 if self.class_values_ is None else int(self.class_values_.size),
            "global_fallback": None if not self.has_target else self.global_pred_,
        })
        return d

    def covariate_stats(self):
        return {
            "mean": [float(v) for v in self.spec.mean_],
            "std": [float(v) for v in self.spec.std_],
            "weights": [float(v) for v in self.spec.w_],
        }

    # -- core -------------------------------------------------------------
    def neighbours(self, Y):
        """Top-k neighbour indices and similarities for raw covariates ``Y``."""
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[None, :]
        Z = self.spec.transform(Y)
        S = self.spec.similarity(Z, self.Z_)
        return top_k(S, self.spec.k)

    def predict(self, Y):
        """Predict at raw covariate rows ``Y (m,p)``.

        Returns a dict of 1-D arrays: ``sim_max``, ``sim_mean``, ``pred``,
        ``uncert``, ``extrap``, and (categorical only) ``class_index``.
        """
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[None, :]
        if Y.size:
            _require_finite(Y, "待预测协变量 (query covariates)",
                            "the raster reader masks nodata before this point")
        m = Y.shape[0]
        if not self.has_target:
            raise RuntimeError(
                "this model has no target variable — use neighbours() for similarity only "
                "该模型未指定目标字段，只能计算相似度"
            )
        if m == 0:
            empty = np.zeros(0, dtype=np.float64)
            return {"sim_max": empty, "sim_mean": empty.copy(), "pred": empty.copy(),
                    "uncert": empty.copy(), "extrap": empty.copy(),
                    "class_index": np.zeros(0, dtype=np.int64)}

        idx, vals = self.neighbours(Y)
        sim_max = vals[:, 0].copy()
        sim_mean = vals.mean(axis=1)
        sharp = self.spec.sharpness

        if self.target_type == "categorical":
            label_idx = self.class_index_[idx]
            best, unc, totals = weighted_vote(vals, label_idx, self.class_values_.size, sharp)
            weak = (totals <= WEAK) | (sim_max <= self.min_sim)
            best = np.where(weak, self.global_class_idx_, best)
            unc = np.where(weak, 1.0, unc)
            pred = np.asarray(self.class_values_)[best]
            class_index = best.astype(np.int64)
        else:
            y_top = self.y_[idx]
            pred, unc, wsum = weighted_predict(vals, y_top, sharp)
            weak = (wsum <= WEAK) | (sim_max <= self.min_sim)
            pred = np.where(weak, self.global_mean_, pred)
            unc = np.where(weak, self.global_std_, unc)
            class_index = np.full(m, -1, dtype=np.int64)

        extrap = (sim_max < self.extrap_threshold).astype(np.float64)
        extrap = np.where(weak, 1.0, extrap)

        return {
            "sim_max": sim_max,
            "sim_mean": sim_mean,
            "pred": np.asarray(pred, dtype=np.float64),
            "uncert": np.asarray(unc, dtype=np.float64),
            "extrap": extrap,
            "class_index": class_index,
        }


# ---------------------------------------------------------------------------
# raster driver
# ---------------------------------------------------------------------------
def _close_with_provenance(writer, model, stats, algorithm):
    """Embed the provenance record in the GeoTIFF itself, then close."""
    items = None
    try:
        from .. import __version__
        from . import meta as META

        record = META.build_record(
            algorithm,
            model_info=model.info(),
            extra={k: v for k, v in stats.items() if k != "output"},
            version=__version__,
        )
        items = META.metadata_items(record)
    except Exception:
        items = None
    writer.close(items)


PREDICT_BANDS = ["sim_max", "sim_mean", "pred", "uncert", "extrap"]
SIMILARITY_BANDS = ["sim_max", "sim_mean"]


class QuantileSketch(object):
    """Streaming quantiles for a value that is known to lie in ``[0, 1]``.

    ``sim_max`` used to be accumulated for the whole map before the quantiles
    were taken: 8 bytes per pixel, i.e. 800 MB on a 10^8-pixel mosaic, for three
    numbers that end up in a log line. A fixed histogram is O(1), deterministic
    (no reservoir sampling, so two runs on the same data agree) and accurate to
    one bin, which is ~1e-4 on the printed three decimals.
    """

    def __init__(self, bins=8192, lo=0.0, hi=1.0):
        self.bins = int(bins)
        self.lo = float(lo)
        self.hi = float(hi)
        self.counts = np.zeros(self.bins, dtype=np.int64)
        self.total = 0

    def add(self, values):
        values = np.asarray(values, dtype=np.float64).ravel()
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        h, _edges = np.histogram(values, bins=self.bins, range=(self.lo, self.hi))
        self.counts += h
        self.total += int(h.sum())

    def quantile(self, q):
        """Interpolated quantile, clipped to ``[lo, hi]``; ``nan`` when empty."""
        if self.total <= 0:
            return float("nan")
        q = float(min(max(q, 0.0), 1.0))
        cum = np.cumsum(self.counts)
        pos = q * self.total
        idx = int(np.searchsorted(cum, pos, side="left"))
        idx = min(max(idx, 0), self.bins - 1)
        width = (self.hi - self.lo) / self.bins
        before = cum[idx - 1] if idx > 0 else 0
        within = self.counts[idx]
        frac = 0.0 if within <= 0 else float(min(max((pos - before) / within, 0.0), 1.0))
        return float(min(max(self.lo + (idx + frac) * width, self.lo), self.hi))

    def summary(self):
        if self.total <= 0:
            return None
        return {"p05": self.quantile(0.05), "p50": self.quantile(0.50),
                "p95": self.quantile(0.95)}


def predict_raster(model, stack, out_path, nodata=-9999.0, max_cells=2000000,
                   progress=None, should_stop=None, band_names=None):
    """Map ``model`` over ``stack`` into a 5-band GeoTIFF.

    Returns summary statistics (valid pixel count, extrapolation share,
    similarity quantiles) that callers write to the log and to the sidecar.
    """
    band_names = band_names or PREDICT_BANDS
    if same_output_as_input(out_path, getattr(stack, "sources", None)):
        raise ValueError(
            "输出路径与协变量输入相同，会覆盖并销毁原始栅格: %s "
            "(output path is one of the covariate inputs; the covariate would be "
            "overwritten)" % out_path)
    n_samples = int(model.y_.size) if model.has_target else int(model.Z_.shape[0])
    bw, bh = block_layout(stack.width, stack.height, max_cells, n_samples=n_samples)
    n_blocks = ((stack.width + bw - 1) // bw) * ((stack.height + bh - 1) // bh)
    p = stack.band_count

    n_valid = 0
    n_extrap = 0
    sim_sketch = QuantileSketch()
    writer = RasterWriter(out_path, stack.width, stack.height, stack.geotransform,
                          stack.projection, band_names, nodata=nodata)
    try:
        for i, (x, y, w, h) in enumerate(iter_windows(stack.width, stack.height, bw, bh)):
            if should_stop is not None and should_stop():
                raise RuntimeError("cancelled by user 已被用户取消")
            vals, valid = stack.read_block(x, y, w, h)
            flat_valid = valid.ravel()
            Y = vals.reshape(-1, p)[flat_valid]
            res = model.predict(Y) if Y.size else None

            out = {}
            for name in band_names:
                arr = np.full(flat_valid.size, nodata, dtype=np.float64)
                if res is not None:
                    arr[flat_valid] = res[name]
                out[name] = arr.reshape(h, w)

            writer.write_block(x, y, [out[name] for name in band_names])

            if res is not None and Y.shape[0]:
                n_valid += int(Y.shape[0])
                n_extrap += int(np.count_nonzero(res["extrap"] > 0.5))
                sim_sketch.add(res["sim_max"])

            if progress is not None:
                progress(int(100.0 * (i + 1) / max(n_blocks, 1)),
                         "已处理 %d/%d 块 (block %d/%d)" % (i + 1, n_blocks, i + 1, n_blocks))
    except BaseException:
        writer.close()
        _remove_partial(out_path)
        raise

    stats = {
        "n_valid_pixels": n_valid,
        "n_extrapolated": n_extrap,
        "extrap_share": (float(n_extrap) / n_valid) if n_valid else 0.0,
        "output": str(out_path),
    }
    q = sim_sketch.summary()
    if q:
        stats["sim_max_quantiles"] = q
    _close_with_provenance(writer, model, stats, "geo3law_predict")
    return stats


def similarity_raster(model, stack, out_path, nodata=-9999.0, max_cells=2000000,
                      progress=None, should_stop=None):
    """Two-band map of ``sim_max`` / ``sim_mean`` (domain-of-applicability view)."""
    if same_output_as_input(out_path, getattr(stack, "sources", None)):
        raise ValueError(
            "输出路径与协变量输入相同，会覆盖并销毁原始栅格: %s "
            "(output path is one of the covariate inputs; the covariate would be "
            "overwritten)" % out_path)
    n_samples = int(model.Z_.shape[0])
    bw, bh = block_layout(stack.width, stack.height, max_cells, n_samples=n_samples)
    n_blocks = ((stack.width + bw - 1) // bw) * ((stack.height + bh - 1) // bh)
    p = stack.band_count
    writer = RasterWriter(out_path, stack.width, stack.height, stack.geotransform,
                          stack.projection, SIMILARITY_BANDS, nodata=nodata)
    sketch = QuantileSketch()
    try:
        for i, (x, y, w, h) in enumerate(iter_windows(stack.width, stack.height, bw, bh)):
            if should_stop is not None and should_stop():
                raise RuntimeError("cancelled by user 已被用户取消")
            vals, valid = stack.read_block(x, y, w, h)
            flat_valid = valid.ravel()
            Y = vals.reshape(-1, p)[flat_valid]
            if Y.size:
                idx, sv = model.neighbours(Y)
                sim_max = sv[:, 0]
                sim_mean = sv.mean(axis=1)
                sketch.add(sim_max)
            else:
                sim_max = np.zeros(0)
                sim_mean = np.zeros(0)
            bands = []
            for data in (sim_max, sim_mean):
                arr = np.full(flat_valid.size, nodata, dtype=np.float64)
                if data.size:
                    arr[flat_valid] = data
                bands.append(arr.reshape(h, w))
            writer.write_block(x, y, bands)
            if progress is not None:
                progress(int(100.0 * (i + 1) / max(n_blocks, 1)),
                         "已处理 %d/%d 块 (block %d/%d)" % (i + 1, n_blocks, i + 1, n_blocks))
    except BaseException:
        writer.close()
        _remove_partial(out_path)
        raise
    stats = {"output": str(out_path)}
    q = sketch.summary()
    if q:
        stats["sim_max_quantiles"] = q
    _close_with_provenance(writer, model, stats, "geo3law_similarity")
    return stats


def predict_points(model, stack, xs, ys):
    """Predict at arbitrary coordinates → dict of arrays plus ``ok`` mask."""
    X, ok = stack.sample_points(xs, ys)
    n = X.shape[0]
    out = {k: np.full(n, np.nan) for k in ("sim_max", "sim_mean", "pred", "uncert", "extrap")}
    out["class_index"] = np.full(n, -1, dtype=np.int64)
    if np.any(ok):
        res = model.predict(X[ok])
        for k in out:
            out[k][ok] = res[k]
    out["ok"] = ok
    return out


__all__ = [
    "ThirdLawModel",
    "predict_raster",
    "predict_points",
    "similarity_raster",
    "PREDICT_BANDS",
    "SIMILARITY_BANDS",
    "QuantileSketch",
]
