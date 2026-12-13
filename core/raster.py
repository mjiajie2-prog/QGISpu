# -*- coding: utf-8 -*-
"""Raster I/O: windowed reading, point sampling and block-wise writing.

All raster access goes through GDAL (bundled with QGIS), never through
``QgsRasterLayer`` block reads, for two reasons:

* we need to write bands incrementally while the previous ones are still being
  computed, and
* ``ReadAsArray`` on a window is the only way to keep memory bounded on a
  50 000 × 50 000 covariate stack.

The module is import-safe when ``osgeo`` is missing (returns ``None`` from
:func:`have_gdal`) so that documentation builds and pure-numpy tests do not
need a GDAL runtime.
"""

from __future__ import annotations

import os

import numpy as np

from ..compat import log_warning

try:  # pragma: no cover
    from osgeo import gdal, osr
except Exception:  # pragma: no cover
    gdal = None
    osr = None


GTIFF_OPTIONS = [
    "TILED=YES",
    "COMPRESS=DEFLATE",
    "PREDICTOR=3",
    "BIGTIFF=IF_SAFER",
    "NUM_THREADS=ALL_CPUS",
]


def have_gdal():
    return gdal is not None


def _require_gdal():
    if gdal is None:
        raise RuntimeError(
            "GDAL (osgeo) is not available. 未找到 GDAL —— 请在 QGIS 中使用本插件。"
        )


class GridMismatch(ValueError):
    """Raised when covariate rasters do not share a common grid."""


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
class RasterStack(object):
    """A list of ``(path, band)`` covariate bands treated as one stack."""

    def __init__(self, sources):
        _require_gdal()
        if not sources:
            raise ValueError("no covariate bands given 未提供协变量波段")
        self.sources = [(str(p), int(b)) for p, b in sources]
        self._datasets = []
        try:
            for path, band in self.sources:
                try:
                    ds = gdal.Open(path, gdal.GA_ReadOnly)
                except RuntimeError as exc:
                    # QGIS enables GDAL exceptions, so a missing file arrives as
                    # RuntimeError before ``ds is None`` can be checked; the raw
                    # message ("No such file or directory") is not actionable.
                    raise ValueError("无法打开栅格 (cannot open raster): %s — %s"
                                     % (path, exc))
                if ds is None:
                    raise ValueError("cannot open raster 无法打开栅格: %s" % path)
                if band < 1 or band > ds.RasterCount:
                    raise ValueError(
                        "band %d out of range for %s (has %d) 波段超范围"
                        % (band, path, ds.RasterCount)
                    )
                self._datasets.append(ds)
            self._items = list(zip(self._datasets, [b for _p, b in self.sources]))
            first = self._datasets[0]
            self.width = first.RasterXSize
            self.height = first.RasterYSize
            self.geotransform = first.GetGeoTransform()
            self.projection = first.GetProjection()
            for ds in self._datasets[1:]:
                if ds.RasterXSize != self.width or ds.RasterYSize != self.height:
                    raise GridMismatch(
                        "covariate rasters differ in size 协变量栅格尺寸不一致: "
                        "%dx%d vs %dx%d"
                        % (self.width, self.height, ds.RasterXSize, ds.RasterYSize)
                    )
                gt = ds.GetGeoTransform()
                if any(abs(a - b) > 1e-8 * max(1.0, abs(b)) for a, b in zip(gt, self.geotransform)):
                    raise GridMismatch(
                        "covariate rasters differ in geotransform 协变量栅格原点/分辨率不一致；"
                        " 请先用 gdalwarp 或 QGIS 重采样到同一格网。"
                    )
            self.band_count = len(self.sources)
            self.nodata = []
            for ds, band in self._items:
                self.nodata.append(ds.GetRasterBand(band).GetNoDataValue())
        except Exception:
            self.close()
            raise

    # -- basics -----------------------------------------------------------
    def names(self):
        return [os.path.basename(p) for p, _b in self.sources]

    def describe(self):
        return [
            {"path": p, "band": b} for p, b in self.sources
        ]

    def close(self):
        self._datasets = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- windowed read ----------------------------------------------------
    def read_block(self, x, y, w, h):
        """Read a window → ``(values (h,w,p) float64, valid (h,w) bool)``."""
        p = self.band_count
        vals = np.empty((h, w, p), dtype=np.float64)
        valid = np.ones((h, w), dtype=bool)
        for i, (ds, band) in enumerate(self._items):
            b = ds.GetRasterBand(band)
            arr = b.ReadAsArray(int(x), int(y), int(w), int(h))
            if arr is None:
                arr = np.zeros((h, w), dtype=np.float64)
            arr = arr.astype(np.float64, copy=False)
            nd = self.nodata[i]
            if nd is not None:
                valid &= ~np.isclose(arr, float(nd), rtol=0.0, atol=1e-9)
            valid &= np.isfinite(arr)
            vals[:, :, i] = arr
        return vals, valid

    # -- point sampling ---------------------------------------------------
    def sample_points(self, xs, ys):
        """Nearest-pixel covariate values at point coordinates.

        Returns ``(X (n,p), ok (n,) bool)``. ``ok`` is False where the pixel
        falls outside the raster or on a nodata cell of any covariate.
        """
        xs = np.asarray(xs, dtype=np.float64).ravel()
        ys = np.asarray(ys, dtype=np.float64).ravel()
        n = xs.size
        inv = gdal.InvGeoTransform(self.geotransform)
        if not inv:
            raise RuntimeError("raster has a non-invertible geotransform 仿射变换不可逆")
        px = inv[0] + inv[1] * xs + inv[2] * ys
        py = inv[3] + inv[4] * xs + inv[5] * ys
        col = np.floor(px).astype(np.int64)
        row = np.floor(py).astype(np.int64)
        inside = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)

        X = np.full((n, self.band_count), np.nan, dtype=np.float64)
        ok = inside.copy()
        idx = np.nonzero(inside)[0]
        if idx.size == 0:
            return X, ok
        cols_in = col[idx]
        rows_in = row[idx]
        for i, (ds, band) in enumerate(self._items):
            b = ds.GetRasterBand(band)
            vals = _read_at_points(b, cols_in, rows_in, self.width)
            nd = self.nodata[i]
            good = np.isfinite(vals)
            if nd is not None:
                good &= ~np.isclose(vals, float(nd), rtol=0.0, atol=1e-9)
            X[idx, i] = np.where(good, vals, np.nan)
            ok[idx] &= good
        return X, ok


#: Upper bound on the number of cells read in one strip while sampling points;
#: 4 M cells × 8 bytes = 32 MB per band.
_POINT_READ_BUDGET_CELLS = 4_000_000


def _read_at_points(band, cols, rows, width):
    """Read one band at scattered pixel positions, in bounded memory.

    The naive version issued one ``ReadAsArray(x, y, 1, 1)`` per point per band:
    30 000 warm cache lookups for 10 000 points × 3 bands, and on a striped
    (non-tiled) GeoTIFF each of those decodes an entire scanline. Reading
    contiguous row strips instead turns thousands of random reads into a handful
    of windowed ones.

    Points are sorted by row and consumed in strips whose height is bounded so
    that one strip never exceeds ``_POINT_READ_BUDGET_CELLS`` — the memory
    ceiling does not depend on how scattered the points are.
    """
    out = np.full(cols.size, np.nan, dtype=np.float64)
    if cols.size == 0:
        return out
    strip_h = max(1, int(_POINT_READ_BUDGET_CELLS // max(int(width), 1)))
    order = np.argsort(rows, kind="stable")
    srows = rows[order]
    scols = cols[order]
    n = srows.size
    start = 0
    while start < n:
        y0 = int(srows[start])
        y1 = y0 + strip_h - 1
        stop = int(np.searchsorted(srows, y1, side="right"))
        stop = min(max(stop, start + 1), n)
        x0 = int(scols[start:stop].min())
        x1 = int(scols[start:stop].max())
        w = x1 - x0 + 1
        h = int(srows[stop - 1]) - y0 + 1
        arr = band.ReadAsArray(x0, y0, w, h)
        if arr is not None:
            sel = order[start:stop]
            out[sel] = arr[srows[start:stop] - y0, scols[start:stop] - x0]
        start = stop
    return out


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------
class RasterWriter(object):
    """Create a GeoTIFF and append block after block.

    Nodata defaults to ``-9999`` rather than ``NaN``: several downstream QGIS
    tools (and every shapefile export) behave badly with float NaN, and the
    value is written into the layer metadata so it is discoverable.
    """

    def __init__(self, path, width, height, geotransform, projection,
                 band_names, nodata=-9999.0, dtype=None):
        _require_gdal()
        self.path = str(path)
        self.width = int(width)
        self.height = int(height)
        self.band_names = list(band_names)
        self.nodata = float(nodata)
        driver = gdal.GetDriverByName("GTiff")
        self.ds = driver.Create(
            self.path, self.width, self.height, len(self.band_names),
            dtype if dtype is not None else gdal.GDT_Float32,
            options=GTIFF_OPTIONS,
        )
        if self.ds is None:
            raise RuntimeError("cannot create output raster 无法创建输出栅格: %s" % self.path)
        self.ds.SetGeoTransform(geotransform)
        if projection:
            self.ds.SetProjection(projection)
        for i, name in enumerate(self.band_names, start=1):
            b = self.ds.GetRasterBand(i)
            b.SetNoDataValue(self.nodata)
            b.SetDescription(name)
            b.Fill(self.nodata)

    def write_block(self, x, y, arrays):
        """``arrays``: list of 2-D numpy arrays, one per band, same window."""
        if isinstance(arrays, np.ndarray) and arrays.ndim == 2:
            arrays = [arrays]
        for i, arr in enumerate(arrays, start=1):
            b = self.ds.GetRasterBand(i)
            b.WriteArray(np.ascontiguousarray(arr.astype(np.float32, copy=False)), int(x), int(y))

    def close(self, metadata=None):
        """Flush and close. ``metadata`` = GDAL metadata items to embed in-file."""
        if self.ds is not None:
            if metadata:
                try:
                    self.ds.SetMetadata({str(k): str(v) for k, v in metadata.items()})
                except (RuntimeError, TypeError, ValueError) as exc:
                    log_warning("Could not embed raster metadata in %s: %s" %
                                (self.path, exc))
            self.ds.FlushCache()
            self.ds = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
#: Target peak size of the similarity block computed for one window.
#: A block of ``c`` pixels against ``n`` samples needs a ``c × n`` matrix, and
#: the distance → top-k path holds roughly three of those alive at once
#: (distance matrix, negated/gathered copy, int64 index array). Sizing blocks by
#: pixel count alone — the previous behaviour — means a 2 000 × 2 000 map with
#: 300 samples tried to allocate 4.5 GB per block and died with MemoryError.
SIMILARITY_BLOCK_BUDGET_BYTES = 192 * 1024 * 1024
_BYTES_PER_CELL_SAMPLE = 8 * 3.0


def block_layout(width, height, max_cells, n_samples=None):
    """Choose a near-square block that keeps ``block_pixels ≤ max_cells``.

    ``n_samples`` (optional) additionally caps the block so that the
    ``block_pixels × n_samples`` similarity matrix stays inside
    :data:`SIMILARITY_BLOCK_BUDGET_BYTES`. ``max_cells`` remains the user-facing
    upper bound (the "分块预算" parameter); this only ever makes blocks smaller,
    and only when the sample table would otherwise blow the budget.
    """
    max_cells = int(max(4096, max_cells))
    n = int(n_samples or 0)
    if n > 0:
        cap = int(SIMILARITY_BLOCK_BUDGET_BYTES / (_BYTES_PER_CELL_SAMPLE * n))
        max_cells = min(max_cells, max(512, cap))
    side = max(1, int(round(max_cells ** 0.5)))
    bw = min(width, side)
    bh = min(height, max(1, max_cells // max(bw, 1)))
    return bw, bh


def iter_windows(width, height, bw, bh):
    for y in range(0, height, bh):
        h = min(bh, height - y)
        for x in range(0, width, bw):
            w = min(bw, width - x)
            yield x, y, w, h


def sidecar_path(raster_path, tag="geo3law"):
    """``…/x.tif`` → ``…/x.geo3law.json`` (reproducibility record)."""
    root, _ext = os.path.splitext(str(raster_path))
    return "%s.%s.json" % (root, tag)


__all__ = [
    "RasterStack",
    "RasterWriter",
    "GridMismatch",
    "block_layout",
    "iter_windows",
    "sidecar_path",
    "have_gdal",
    "GTIFF_OPTIONS",
]
