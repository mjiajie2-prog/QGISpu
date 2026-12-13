# -*- coding: utf-8 -*-
"""Bilingual terminology tables — the single source of truth for UI wording.

Design decision (see docs/i18n.md): the UI is **Chinese first, English in
parentheses**. Chinese GIS/mapping users have strong intuition for
"地理相似性" / "空间分异" / "代表性" but often not for "LISA" / "GWR" / "AOA",
so the Chinese string leads and the English term is only an annotation.

Both the Processing algorithms and the Dock panel import these tables, which
guarantees that the same option is called the same thing everywhere and that
``qgis_process describe`` prints something a reviewer can map back to the docs.
"""

from __future__ import annotations

# --- similarity families ----------------------------------------------------
FAMILIES = [
    ("kernel", "距离核 (distance kernel) — 先算综合距离，再映射为相似度"),
    ("membership", "逐变量隶属度 (per-variable membership) — 先算各变量相似度，再加权聚合"),
]

# --- distance metrics -------------------------------------------------------
METRICS = [
    ("euclidean", "欧氏距离 (Euclidean, 标准化后)"),
    ("manhattan", "曼哈顿距离 (Manhattan, 标准化后)"),
    ("mahalanobis", "马氏距离 (Mahalanobis, 考虑变量相关性)"),
]

# --- radial kernels / membership functions ---------------------------------
KERNELS = [
    ("gaussian", "高斯核 (Gaussian) — exp(-d²/2h²)，平滑，推荐默认"),
    ("exponential", "指数核 (Exponential) — exp(-d/h)，长尾，邻域影响更分散"),
    ("inverse", "反距离核 (Inverse) — 1/(1+(d/h)²)，数值稳定，适合量纲混杂"),
    ("linear", "线性核 (Linear) — max(0, 1-d/h)，硬截断，可解释性最强"),
    ("trapezoid", "梯形核 (Trapezoid) — 内含完全相似平台，外缘线性衰减"),
]

# --- aggregation of per-variable membership --------------------------------
AGGREGATES = [
    ("weighted_mean", "加权平均 (weighted mean) — 允许变量间补偿，推荐默认"),
    ("geometric_mean", "几何平均 (geometric mean) — 抑制短板补偿，较严格"),
    ("min", "最小值 / 限制因子 (minimum) — 最严格，类 Liebig 限制律"),
]

# --- covariate weights -----------------------------------------------------
WEIGHT_MODES = [
    ("equal", "等权 (equal weights)"),
    ("inverse_variance", "方差倒数 (inverse variance) — 数据自身离散度"),
    ("inverse_range", "极差倒数 (inverse range) — 抗异常值"),
]

# --- target types ----------------------------------------------------------
TARGET_TYPES = [
    ("continuous", "连续值 (continuous) — 相似度加权平均"),
    ("categorical", "类别 (categorical) — 相似度加权投票"),
]

# --- reliability / extrapolation ------------------------------------------
RELIABILITY_DOC = {
    "sim_max": "到最近样本的相似度；值低说明像元落在样本协变量空间之外（外推区）。",
    "sim_mean": "top-k 邻域的平均相似度；值低说明局部样本稀疏，预测更依赖远处样本。",
    "pred": "相似度加权推断值（连续）或类别码（分类）。",
    "uncert": "top-k 邻域内的加权离散度（连续）或 1-最大类得票率（分类）。",
    "extrap": "外推标记：sim_max < 阈值 时为 1，建议在成果图中单独制图或掩膜。",
    "rep_score": "该样本在全部推断位置上进入 top-k 的比例；全部样本之和等于 k。",
}

FIELD_ALIASES = {
    "sim_max": "sim_max",
    "sim_mean": "sim_mean",
    "pred": "pred",
    "uncert": "uncert",
    "extrap": "extrap",
    "rep_score": "rep_score",
}

# --- algorithm display names ----------------------------------------------
ALG_NAMES = {
    "similarity_raster": "01 相似度图层 (Similarity to samples)",
    "predict": "02 地理相似性预测 (Similarity-based prediction)",
    "classify": "03 相似性分类 (Similarity-based classification)",
    "loo_cv": "04 留一交叉验证 (Leave-one-out CV)",
    "sensitivity": "05 敏感性分析 (Sensitivity analysis)",
    "represent": "06 代表性评分 (Representativeness)",
    "sampling": "07 相似性采样设计 (Similarity-based sampling)",
    "selftest": "00 内置自检 (Built-in self-test)",
}


def short_label(text):
    """Trim the explanation off a label: ``"高斯核 (Gaussian) — exp(...)"`` → ``"高斯核 (Gaussian)"``.

    The Dock panel is ~400 px wide; the Processing toolbox is not. Same source
    strings, two presentations — that is why the explanation lives after a
    dash instead of being a separate table.
    """
    head = str(text).split(" — ")[0]
    return head if len(head) <= 34 else head[:32] + "…"


def label_of(table, value):
    for key, text in table:
        if key == value:
            return text
    return str(value)


def index_of(table, value):
    for i, (key, _text) in enumerate(table):
        if key == value:
            return i
    return 0


def value_at(table, index):
    try:
        return table[int(index)][0]
    except Exception:
        return table[0][0]
