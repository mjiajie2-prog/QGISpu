# -*- coding: utf-8 -*-
"""QGIS-dependent I/O helpers (the only ``core`` module that imports PyQGIS).

Why here and not in ``algorithms/``: the Dock panel and the Processing
algorithms must read sample points **identically**, otherwise the panel becomes
a second implementation that silently drifts. Both call
:func:`read_samples`; the algorithms add only the Processing-specific wrapping.

Import is lazy (inside the functions) so that ``import geo3law.core.selftest``
still works in a plain interpreter.
"""

from __future__ import annotations

import numpy as np


class SampleSet(object):
    """Result of reading a point layer against a covariate stack."""

    def __init__(self, xs, ys, values, ok, class_labels, field_name, n_total,
                 feat_ids, X_all):
        self.xs = xs
        self.ys = ys
        self.values = values          # target values / class codes, valid rows only
        self.ok = ok                  # mask over the *iterated* features
        self.class_labels = class_labels
        self.field_name = field_name
        self.n_total = n_total
        self.feat_ids = feat_ids      # feature ids of the valid rows
        self.X_all = X_all            # covariates for every iterated feature

    @property
    def X(self):
        return self.X_all[self.ok] if self.X_all.shape[0] == self.ok.size else self.X_all

    @property
    def n_valid(self):
        return int(self.values.size)


def layer_crs(obj):
    """``sourceCrs()`` for processing sources, ``crs()`` for map layers."""
    for attr in ("sourceCrs", "crs"):
        if hasattr(obj, attr):
            try:
                return getattr(obj, attr)()
            except (AttributeError, RuntimeError) as exc:
                from ..compat import log_warning

                log_warning("Could not read layer CRS via %s: %s" % (attr, exc))
                continue
    return None


def iter_features(obj, request=None):
    try:
        return obj.getFeatures(request) if request is not None else obj.getFeatures()
    except TypeError:
        return obj.getFeatures()


def is_missing_value(value):
    """True for NULL in every shape PyQGIS hands it back.

    ``feat[field]`` on a NULL double returns a ``QVariant`` whose ``repr`` is
    ``NULL`` — not ``None``. 0.1.2 only checked ``is None`` and then ``float()``
    on the variant, which raised and pushed the value down the "text label"
    path: a numeric field with 140 NULLs became one category named ``"NULL"``,
    every row counted as valid, and the plugin trained a single-class model
    (measured: "有效 140", classes=[0.0]). That is a fake result, not a warning.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, float):
        return value != value            # NaN
    try:
        from qgis.core import NULL
    except ImportError:
        NULL = None
    if NULL is not None:
        if value == NULL:
            return True
    is_null = getattr(value, "isNull", None)
    if callable(is_null):
        try:
            return bool(is_null())
        except (AttributeError, RuntimeError, TypeError) as exc:
            from ..compat import log_warning

            log_warning("Could not inspect a QGIS null value: %s" % exc)
            return False
    return False


def read_samples(obj, stack, field_name=None, feedback=None):
    """Sample the covariate stack at every geometry of ``obj``.

    ``obj`` may be a ``QgsVectorLayer`` (Dock) or a ``QgsProcessingFeatureSource``
    (algorithms). Coordinates are reprojected to the raster CRS when needed.
    """
    from qgis.core import (
        QgsCoordinateReferenceSystem,
        QgsCoordinateTransform,
        QgsProject,
    )

    dst_crs = QgsCoordinateReferenceSystem()
    if stack.projection:
        dst_crs = QgsCoordinateReferenceSystem.fromWkt(stack.projection)
    src_crs = layer_crs(obj)
    transform = None
    if dst_crs.isValid() and src_crs is not None and src_crs.isValid() and src_crs != dst_crs:
        transform = QgsCoordinateTransform(src_crs, dst_crs,
                                           QgsProject.instance().transformContext())
        if feedback is not None:
            feedback.pushInfo("坐标转换 (reproject): %s → %s"
                              % (src_crs.authid() or "?", dst_crs.authid() or "?"))
    elif dst_crs.isValid() and (src_crs is None or not src_crs.isValid()) and feedback is not None:
        # Silent assumption of the raster CRS is the classic way to get a map
        # that is 1 000 km off; the coordinates are used as-is, so say so.
        feedback.pushWarning(
            "样点图层没有坐标系，其坐标被直接按协变量栅格坐标系 (%s) 解释；"
            "如不符请先给样点图层指定 CRS。 (sample layer has no CRS; coordinates "
            "are interpreted in the covariate CRS)" % (dst_crs.authid() or "?"))

    xs, ys, raw, fids = [], [], [], []
    for feat in iter_features(obj):
        geom = feat.geometry()
        if geom is None or geom.isNull() or geom.isEmpty():
            continue
        pt = geom.asPoint() if geom.type() == 0 else geom.centroid().asPoint()
        if transform is not None:
            pt = transform.transform(pt)
        xs.append(pt.x())
        ys.append(pt.y())
        raw.append(None if field_name is None else feat[field_name])
        fids.append(feat.id())

    if not xs:
        return SampleSet(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, bool),
                         None, field_name, 0, [], np.zeros((0, stack.band_count)))

    X, ok = stack.sample_points(xs, ys)

    values = np.full(len(raw), np.nan, dtype=np.float64)
    class_labels = None
    n_missing = 0
    if field_name is not None:
        numeric = np.full(len(raw), np.nan, dtype=np.float64)
        text = [None] * len(raw)          # 非空且无法解析为数值的值
        for i, v in enumerate(raw):
            if is_missing_value(v):
                n_missing += 1             # NULL / QVariant(NULL) / blank
                continue
            if isinstance(v, str):
                try:
                    numeric[i] = float(v)
                    continue
                except ValueError:
                    text[i] = v.strip()
                    continue
            try:
                numeric[i] = float(v)
            except (TypeError, ValueError):
                text[i] = str(v).strip()
        n_num = int(np.count_nonzero(np.isfinite(numeric)))
        n_txt = sum(1 for t in text if t)
        if n_txt and not n_num:
            # 整列都是文本 → 类别，按文本取值编码
            uniq = sorted({t for t in text if t})
            lookup = {u: i for i, u in enumerate(uniq)}
            class_labels = uniq
            for i, t in enumerate(text):
                if t:
                    values[i] = lookup.get(t, np.nan)
            if feedback is not None and n_missing:
                feedback.pushWarning(
                    "目标字段 '%s' 有 %d 个空值已剔除，类别基于剩余的 %d 个文本值。 "
                    "(%d NULL values dropped)" % (field_name, n_missing, n_txt, n_missing))
        elif n_txt and n_num:
            # 数值列里混进少数文本（"N/A"、"1,5"）：按数值处理，文本算缺失。
            # 旧行为是整列退化为类别标签 —— 结果是解析成功的数值全部变成 NaN，
            # 只剩那几行文本参与建模，且不报错。
            values = numeric
            if feedback is not None:
                feedback.pushWarning(
                    "目标字段 '%s' 有 %d 个值无法解析为数值（如 '%s'），已按缺失值处理；"
                    "%d 个数值保留为连续目标。 (kept numeric, %d unparseable → NULL)"
                    % (field_name, n_txt, next((t for t in text if t), ""), n_num, n_txt))
        else:
            values = numeric
        if feedback is not None and n_missing and n_num:
            feedback.pushInfo("目标字段 '%s': %d 个空值已剔除 (NULL values dropped)"
                              % (field_name, n_missing))
        if feedback is not None and raw and n_missing == len(raw):
            feedback.pushWarning(
                "目标字段 '%s' 全部为空：没有任何可用目标值，无法建模。 "
                "(target field is entirely NULL)" % field_name)

    ok = np.asarray(ok, dtype=bool)
    if field_name is not None:
        ok &= np.isfinite(values)

    return SampleSet(np.asarray(xs, dtype=np.float64)[ok],
                     np.asarray(ys, dtype=np.float64)[ok],
                     values[ok], ok, class_labels, field_name, len(raw),
                     [int(f) for f in np.asarray(fids)[ok]], X)


def is_text_field(field):
    from ..compat import field_type, log_warning

    type_getter = getattr(field, "type", None)
    if callable(type_getter):
        try:
            return int(type_getter()) == int(field_type("string"))
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            log_warning("Could not inspect a field's Qt type: %s" % exc)
    name_getter = getattr(field, "typeName", None)
    if callable(name_getter):
        try:
            return str(name_getter()).lower() in ("string", "text")
        except (AttributeError, RuntimeError, TypeError) as exc:
            log_warning("Could not inspect a field's type name: %s" % exc)
    return False


def detect_target_type(fields, field_name, values):
    """Heuristic target-type detection, overridable by the user."""
    idx = fields.lookupField(field_name) if hasattr(fields, "lookupField") else -1
    if idx < 0:
        return "continuous", "字段不存在 (missing field)"
    if is_text_field(fields.at(idx)):
        return "categorical", "文本字段 → 类别 (text field)"
    uniq = np.unique(values[np.isfinite(values)])
    if uniq.size and uniq.size <= 20 and np.all(np.abs(uniq - np.round(uniq)) < 1e-9):
        return "categorical", "整数且类别数≤20 → 类别 (integer codes)"
    return "continuous", "数值 → 连续 (numeric)"


__all__ = ["SampleSet", "read_samples", "detect_target_type", "is_text_field", "layer_crs"]
