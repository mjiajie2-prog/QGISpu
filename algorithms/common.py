# -*- coding: utf-8 -*-
"""Shared plumbing for the Processing algorithms.

Every algorithm in this provider is a thin shell: parameters → :mod:`core` →
outputs + provenance. Nothing algorithmic lives here on purpose — it keeps the
algorithms small enough to review, and lets the Dock panel drive exactly the
same code path (no second implementation to drift).
"""

from __future__ import annotations

import numpy as np

from qgis.core import (
    QgsField,
    QgsFields,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterField,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterDestination,
)

from .. import params as LEX
from ..compat import field_type, number_type, param_flag, source_type
from ..core import qgis_io as qio
from ..core.raster import RasterStack

# --- parameter ids (stable: they appear in models, batch files, scripts) -----
COVARIATES = "COVARIATES"
ALL_BANDS = "ALL_BANDS"
SAMPLES = "SAMPLES"
FIELD = "FIELD"
TARGET_TYPE = "TARGET_TYPE"
FAMILY = "FAMILY"
METRIC = "METRIC"
KERNEL = "KERNEL"
K = "K"
BANDWIDTH_FACTOR = "BANDWIDTH_FACTOR"
BANDWIDTH = "BANDWIDTH"
SHARPNESS = "SHARPNESS"
AGGREGATE = "AGGREGATE"
WEIGHT_MODE = "WEIGHT_MODE"
MAX_CELLS = "MAX_CELLS"
EXTRAP_THRESHOLD = "EXTRAP_THRESHOLD"
OUTPUT = "OUTPUT"
OUTPUT_TABLE = "OUTPUT_TABLE"
OUTPUT_VECTOR = "OUTPUT_VECTOR"
K_LIST = "K_LIST"
BW_LIST = "BW_LIST"
KERNEL_SET = "KERNEL_SET"
METRIC_SET = "METRIC_SET"
FAMILY_SET = "FAMILY_SET"
N_SELECT = "N_SELECT"
START_MODE = "START_MODE"
CLASS_FIELD = "CLASS_FIELD"

TARGET_TYPES = [
    ("auto", "自动识别 (auto: 文本或少量整数→类别，其余→连续)"),
    ("continuous", "连续值 (continuous)"),
    ("categorical", "类别 (categorical)"),
]

START_MODES = [
    ("centroid", "从最典型位置开始 (start at the most typical site)"),
    ("extreme", "从最边缘位置开始 (start at the most extreme site)"),
]


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------
def fail(cn, en=""):
    """Bilingual Processing exception — Chinese first, English in brackets."""
    raise QgsProcessingException(cn if not en else "%s (%s)" % (cn, en))


# ---------------------------------------------------------------------------
# parameter factories
# ---------------------------------------------------------------------------
def _flag(p, advanced):
    if advanced:
        p.setFlags(p.flags() | param_flag("Advanced"))
    return p


def add_enum(alg, name, description, table, default=0, advanced=False):
    p = QgsProcessingParameterEnum(name, description, options=[t for _k, t in table],
                                   defaultValue=default, allowMultiple=False)
    return alg.addParameter(_flag(p, advanced))


def add_enum_multi(alg, name, description, table, default=None):
    p = QgsProcessingParameterEnum(name, description, options=[t for _k, t in table],
                                   defaultValue=default if default is not None else [0],
                                   allowMultiple=True)
    return alg.addParameter(p)


def add_number(alg, name, description, default, minimum=None, maximum=None,
               decimals=2, advanced=False):
    if decimals <= 0:
        p = QgsProcessingParameterNumber(name, description, type=number_type("Integer"),
                                         defaultValue=int(default))
        if minimum is not None:
            p.setMinimum(int(minimum))
        if maximum is not None:
            p.setMaximum(int(maximum))
    else:
        p = QgsProcessingParameterNumber(name, description, type=number_type("Double"),
                                         defaultValue=float(default))
        if minimum is not None:
            p.setMinimum(float(minimum))
        if maximum is not None:
            p.setMaximum(float(maximum))
    return alg.addParameter(_flag(p, advanced))


def enum_value(alg, parameters, context, name, table):
    return LEX.value_at(table, alg.parameterAsEnum(parameters, name, context))


def enum_values(alg, parameters, context, name, table):
    idx = alg.parameterAsEnums(parameters, name, context)
    return [LEX.value_at(table, i) for i in idx] if idx else [table[0][0]]


# ---------------------------------------------------------------------------
# common parameter blocks
# ---------------------------------------------------------------------------
def add_covariate_params(alg, with_bands=True):
    alg.addParameter(QgsProcessingParameterMultipleLayers(
        COVARIATES,
        "协变量栅格 (covariates: 环境变量的空间表达)",
        layerType=source_type("Raster"),
    ))
    if with_bands:
        alg.addParameter(_flag(QgsProcessingParameterBoolean(
            ALL_BANDS,
            "使用每个栅格的全部波段 (use every band of each raster)",
            defaultValue=True), True))


def add_sample_params(alg, with_field=True, with_target=True):
    alg.addParameter(QgsProcessingParameterFeatureSource(
        SAMPLES,
        "样点图层 (sample points: 已知目标值的训练点)",
        types=[source_type("VectorPoint"), source_type("VectorAnyGeometry")],
    ))
    if with_field:
        alg.addParameter(QgsProcessingParameterField(
            FIELD,
            "目标字段 (target field)",
            parentLayerParameterName=SAMPLES,
            allowMultiple=False,
            optional=not with_target,
        ))
    if with_target:
        add_enum(alg, TARGET_TYPE, "目标类型 (target type)", TARGET_TYPES, default=0, advanced=True)


def add_similarity_params(alg):
    """The five knobs that define "similar"; grouped so they read as a unit."""
    add_enum(alg, FAMILY, "相似度族 (similarity family)", LEX.FAMILIES, default=0)
    add_enum(alg, METRIC, "距离度量 (distance metric)", LEX.METRICS, default=0)
    add_enum(alg, KERNEL, "核函数 / 隶属函数 (kernel or membership function)",
             LEX.KERNELS, default=0)
    add_number(alg, K, "邻域大小 k (number of most similar samples)",
               default=12, minimum=1, maximum=100000, decimals=0)
    add_number(alg, BANDWIDTH_FACTOR, "带宽系数 (bandwidth factor × auto)",
               default=1.0, minimum=0.01, maximum=100.0, decimals=2, advanced=True)
    add_number(alg, BANDWIDTH, "绝对带宽 (absolute bandwidth, 0 = auto)",
               default=0.0, minimum=0.0, decimals=3, advanced=True)
    add_number(alg, SHARPNESS, "尖锐度 p (sharpness exponent of the weights)",
               default=1.0, minimum=0.0, maximum=100.0, decimals=2, advanced=True)
    add_enum(alg, AGGREGATE, "聚合方式 (how per-variable similarity combines)",
             LEX.AGGREGATES, default=0, advanced=True)
    add_enum(alg, WEIGHT_MODE, "协变量权重 (covariate weights)",
             LEX.WEIGHT_MODES, default=0, advanced=True)
    add_number(alg, MAX_CELLS, "分块预算 (block budget: pixels per block)",
               default=2000000, minimum=10000, decimals=0, advanced=True)


def add_raster_output(alg, name=OUTPUT, description="输出栅格 (output raster)"):
    return alg.addParameter(QgsProcessingParameterRasterDestination(name, description))


def add_table_output(alg, name=OUTPUT_TABLE, description="输出表 (output table)"):
    return alg.addParameter(QgsProcessingParameterFeatureSink(
        name, description, type=source_type("Vector"), createByDefault=True))


def sim_kwargs(alg, parameters, context):
    """Read the similarity block → kwargs for :class:`SimilaritySpec`."""
    return dict(
        family=enum_value(alg, parameters, context, FAMILY, LEX.FAMILIES),
        metric=enum_value(alg, parameters, context, METRIC, LEX.METRICS),
        kernel=enum_value(alg, parameters, context, KERNEL, LEX.KERNELS),
        k=int(alg.parameterAsInt(parameters, K, context)),
        bandwidth_factor=float(alg.parameterAsDouble(parameters, BANDWIDTH_FACTOR, context)),
        bandwidth=float(alg.parameterAsDouble(parameters, BANDWIDTH, context)) or None,
        sharpness=float(alg.parameterAsDouble(parameters, SHARPNESS, context)),
        aggregate=enum_value(alg, parameters, context, AGGREGATE, LEX.AGGREGATES),
        weight_mode=enum_value(alg, parameters, context, WEIGHT_MODE, LEX.WEIGHT_MODES),
    )


def block_budget(alg, parameters, context):
    try:
        return int(alg.parameterAsInt(parameters, MAX_CELLS, context))
    except Exception:
        return 2000000


# ---------------------------------------------------------------------------
# reading inputs
# ---------------------------------------------------------------------------
def raster_path_of(layer):
    """Extract a local GDAL path from a map layer, or fail with a clear message."""
    if layer is None:
        fail("栅格图层为空", "empty raster layer")
    try:
        uri = layer.dataProvider().dataSourceUri()
    except Exception:
        uri = layer.source()
    path = str(uri).split("|")[0]
    if not path or not __import__("os").path.exists(path):
        fail("仅支持本地栅格文件，无法读取: %s" % path, "local GDAL-readable rasters only")
    return path


def covariate_sources(alg, parameters, context):
    layers = alg.parameterAsLayerList(parameters, COVARIATES, context)
    if not layers:
        fail("请至少提供一个协变量栅格", "at least one covariate raster is required")
    try:
        use_all = bool(alg.parameterAsBoolean(parameters, ALL_BANDS, context))
    except Exception:
        use_all = True
    sources = []
    for layer in layers:
        path = raster_path_of(layer)
        count = int(layer.bandCount()) if hasattr(layer, "bandCount") else 1
        bands = range(1, max(1, count) + 1) if use_all else [1]
        for b in bands:
            sources.append((path, int(b)))
    return sources


def open_stack(alg, parameters, context):
    try:
        return RasterStack(covariate_sources(alg, parameters, context))
    except QgsProcessingException:
        raise
    except Exception as exc:
        fail("无法打开协变量栅格栈，请确认所有栅格同格网/同坐标系: %s" % exc,
             "cannot open the covariate stack")


class TrainingData(object):
    """Samples plus their covariate values and target codes."""

    def __init__(self, stack, xs, ys, values, ok, class_labels, target_type,
                 source, field_name, n_total, X_all=None, feat_ids=None):
        self.stack = stack
        self.xs = xs
        self.ys = ys
        self.values = values
        self.ok = ok
        self.class_labels = class_labels
        self.target_type = target_type
        self.source = source
        self.field_name = field_name
        self.n_total = n_total
        self.X_all = np.zeros((0, stack.band_count)) if X_all is None else X_all
        self.feat_ids = [] if feat_ids is None else [int(v) for v in feat_ids]

    @property
    def X(self):
        """Covariate matrix of the *valid* samples, ``(n_valid, p)``."""
        return self.X_all[self.ok] if self.X_all.shape[0] == self.ok.size else self.X_all

    @property
    def n(self):
        return int(self.values.size)

    @property
    def n_valid(self):
        return int(self.values.size)


def load_training(alg, parameters, context, feedback, need_field=True):
    """Read covariates at the sample points → :class:`TrainingData`.

    The actual reading lives in :func:`geo3law.core.qgis_io.read_samples` so
    that the Dock panel and the algorithms cannot diverge.
    """
    stack = open_stack(alg, parameters, context)
    source = alg.parameterAsSource(parameters, SAMPLES, context)
    if source is None:
        fail("无法读取样点图层", "cannot read the sample layer")

    field_name = alg.parameterAsString(parameters, FIELD, context) or None
    if need_field and not field_name:
        fail("请选择目标字段", "a target field is required")

    samples = qio.read_samples(source, stack, field_name, feedback)
    if samples.n_valid < 3:
        fail("有效样点不足 3 个：请检查坐标系是否一致、目标字段是否有空值、"
             "协变量在样点处是否为 NoData",
             "fewer than 3 usable samples")

    target_type = "continuous"
    if field_name is not None:
        choice = enum_value(alg, parameters, context, TARGET_TYPE, TARGET_TYPES)
        detected, why = qio.detect_target_type(source.fields(), field_name, samples.values)
        target_type = detected if choice == "auto" else choice
        if samples.class_labels is not None:
            target_type = "categorical"
        feedback.pushInfo("目标类型判定 (target type): %s — %s" % (target_type, why))

    feedback.pushInfo("样点 (samples): 总计 %d, 有效 %d, 协变量维数 %d"
                      % (samples.n_total, samples.n_valid, stack.band_count))
    return TrainingData(stack, samples.xs, samples.ys, samples.values, samples.ok,
                        samples.class_labels, target_type, source, field_name,
                        samples.n_total, X_all=samples.X_all, feat_ids=samples.feat_ids)


# ---------------------------------------------------------------------------
# output helpers
# ---------------------------------------------------------------------------
def fields_from(names_types):
    fields = QgsFields()
    for name, kind in names_types:
        qv = field_type({"int": "int", "text": "string", "long": "long"}.get(kind, "double"))
        fields.append(QgsField(name, qv))
    return fields


def sink_fields(names_types):
    return fields_from(names_types)


class Progress(object):
    """Throttled bridge between core callbacks and ``QgsProcessingFeedback``."""

    def __init__(self, feedback=None, prefix=""):
        self.feedback = feedback
        self.prefix = prefix
        self._last = -100

    def __call__(self, pct, message=""):
        if self.feedback is None:
            return
        if self.feedback.isCanceled():
            raise QgsProcessingException("cancelled by user 已被用户取消")
        self.feedback.setProgress(int(max(0, min(100, pct))))
        if message and (pct - self._last >= 10 or pct >= 100):
            self._last = pct
            self.feedback.pushInfo(("[%s] " % self.prefix if self.prefix else "") + message)

    def info(self, message):
        if self.feedback is not None:
            self.feedback.pushInfo(message)

    def should_stop(self):
        return bool(self.feedback is not None and self.feedback.isCanceled())


ALG_GROUP = "Geo3Law — 地理学第三定律"
ALG_GROUP_ID = "geo3law"


__all__ = [
    "COVARIATES", "ALL_BANDS", "SAMPLES", "FIELD", "TARGET_TYPE", "FAMILY", "METRIC",
    "KERNEL", "K", "BANDWIDTH_FACTOR", "BANDWIDTH", "SHARPNESS", "AGGREGATE",
    "WEIGHT_MODE", "MAX_CELLS", "EXTRAP_THRESHOLD", "OUTPUT", "OUTPUT_TABLE",
    "OUTPUT_VECTOR", "K_LIST", "BW_LIST", "KERNEL_SET", "METRIC_SET", "FAMILY_SET",
    "N_SELECT", "START_MODE", "TARGET_TYPES", "START_MODES", "ALG_GROUP", "ALG_GROUP_ID",
    "fail", "add_enum", "add_enum_multi", "add_number", "enum_value", "enum_values",
    "add_covariate_params", "add_sample_params", "add_similarity_params",
    "add_raster_output", "add_table_output", "sim_kwargs", "block_budget",
    "open_stack", "covariate_sources", "raster_path_of", "load_training",
    "TrainingData", "fields_from", "sink_fields", "Progress",
]
