# -*- coding: utf-8 -*-
"""02 地理相似性预测 / 03 相似性分类 — the two core inference operators.

Both share one code path; only the aggregation of the top-k neighbourhood
differs (weighted mean vs. weighted vote). Every output carries the same five
semantic bands so that downstream models and scripts never have to guess:

======  =====================================================================
band    meaning
======  =====================================================================
sim_max 到最近样点的相似度（域外诊断）
sim_mean top-k 邻域平均相似度（局部样本密度诊断）
pred    相似度加权推断值（分类时为类别码）
uncert  邻域加权离散度 / (1 − 最大类得票率)
extrap  外推标记 0/1（sim_max < 阈值）
======  =====================================================================
"""

from __future__ import annotations

from qgis.core import QgsProcessingParameterNumber

from .. import params as LEX
from ..compat import number_type
from ..core.engine import ThirdLawModel, predict_raster
from ..core.similarity import SimilaritySpec
from .base import Geo3LawAlgorithm
from .common import (
    EXTRAP_THRESHOLD,
    OUTPUT,
    Progress,
    add_covariate_params,
    add_raster_output,
    add_sample_params,
    add_similarity_params,
    block_budget,
    load_training,
    sim_kwargs,
)

BAND_ORDER = ["sim_max", "sim_mean", "pred", "uncert", "extrap"]
BAND_MEANING = {
    "sim_max": "similarity to the nearest sample 到最近样点的相似度",
    "sim_mean": "mean similarity of the top-k neighbourhood top-k 邻域平均相似度",
    "pred": "similarity-weighted prediction 相似度加权推断值",
    "uncert": "local dispersion / 1-max class share 邻域离散度或类别不确定度",
    "extrap": "1 = outside the sample domain 外推标记",
}


def _add_extrap_param(alg):
    p = QgsProcessingParameterNumber(
        EXTRAP_THRESHOLD,
        "外推阈值 (extrapolation threshold on sim_max)",
        type=number_type("Double"), defaultValue=0.5,
    )
    p.setMinimum(0.0)
    p.setMaximum(1.0)
    alg.addParameter(p)


def _report(feedback, stats, model):
    feedback.pushInfo("有效像元 (valid pixels): %d" % stats.get("n_valid_pixels", 0))
    share = stats.get("extrap_share", 0.0)
    feedback.pushInfo("外推像元占比 (extrapolated share): %.2f%%" % (100.0 * share))
    q = stats.get("sim_max_quantiles") or {}
    if q:
        feedback.pushInfo("sim_max 分位数: p05=%.3f  p50=%.3f  p95=%.3f"
                          % (q.get("p05", 0), q.get("p50", 0), q.get("p95", 0)))
    if share > 0.2:
        feedback.pushWarning(
            "外推像元超过 20%：预测图的大部分区域缺少足够相似的样点，"
            "建议在成果图中单独标出 extrap=1 的区域，或补充样本。"
            " (more than 20% of the map is extrapolation)")
    if model.target_type == "categorical":
        feedback.pushInfo("类别 (classes): %s"
                          % ", ".join(str(v) for v in model.class_values_))


class PredictAlgorithm(Geo3LawAlgorithm):
    """在"相似样本"邻域内做相似度加权推断，生成连续属性预测图。

    方法：对每个像元计算其与全部样点的地理环境相似度，取最相似的 k 个样点，
    以相似度为权重（可加尖锐度 p）加权平均其目标值；同时输出最近样本相似度、
    邻域平均相似度、邻域离散度和外推标记。

    输出栅格波段：``sim_max``, ``sim_mean``, ``pred``, ``uncert``, ``extrap``。
    参数与指纹写入图层元数据及同名 ``.geo3law.json``，便于复现。

    建议：先用"05 敏感性分析"确定 k 与核函数，再用本算法出图。
    """

    ALG_ID = "geo3law_predict"
    OUTPUT_IDS = (OUTPUT,)

    def displayName(self):
        return LEX.ALG_NAMES["predict"]

    def initAlgorithm(self, config=None):
        add_covariate_params(self)
        add_sample_params(self)
        add_similarity_params(self)
        _add_extrap_param(self)
        add_raster_output(self, OUTPUT, "输出预测栅格 (bands: %s)" % ", ".join(BAND_ORDER))

    def processAlgorithm(self, parameters, context, feedback):
        data = load_training(self, parameters, context, feedback)
        spec = SimilaritySpec(**sim_kwargs(self, parameters, context))
        model = ThirdLawModel(
            spec, data.X, data.values,
            target_type=data.target_type,
            extrap_threshold=float(self.parameterAsDouble(parameters, EXTRAP_THRESHOLD, context)),
        )
        feedback.pushInfo("模型 (model): %s" % model.info())
        if model.target_type == "categorical":
            feedback.pushWarning("目标字段被判定为类别型，建议改用 '03 相似性分类' 算法。")

        out_path = self.parameterAsOutputLayer(parameters, OUTPUT, context)
        progress = Progress(feedback, "预测")
        stats = predict_raster(
            model, data.stack, out_path, nodata=-9999.0,
            max_cells=block_budget(self, parameters, context),
            progress=progress, should_stop=progress.should_stop,
            band_names=BAND_ORDER,
        )
        _report(feedback, stats, model)

        record = self.build_record(
            model=model.info(),
            extra={"outputs": {"raster": out_path},
                   "bands": {b: BAND_MEANING[b] for b in BAND_ORDER},
                   **{k: v for k, v in stats.items() if k != "output"},
                   "covariates": data.stack.describe(),
                   "covariate_stats": model.covariate_stats(),
                   "nodata": -9999.0},
        )
        self.persist(OUTPUT, out_path, record)
        self.log_record(feedback, record)
        return {OUTPUT: out_path}


class ClassifyAlgorithm(Geo3LawAlgorithm):
    """按"相似样本"的类别做相似度加权投票，生成类别分布图。

    与"02 预测"的区别仅在邻域聚合：此处对 top-k 样点的类别做加权投票，
    ``uncert`` = 1 − 最大类得票率（0 表示一致，越大越不确定）。

    输出栅格波段：``sim_max``, ``sim_mean``, ``pred``(类别码), ``uncert``, ``extrap``。
    类别码与原始类别名称的对照写入图层元数据与 ``.geo3law.json``。
    """

    ALG_ID = "geo3law_classify"
    OUTPUT_IDS = (OUTPUT,)

    def displayName(self):
        return LEX.ALG_NAMES["classify"]

    def initAlgorithm(self, config=None):
        add_covariate_params(self)
        add_sample_params(self)
        add_similarity_params(self)
        _add_extrap_param(self)
        add_raster_output(self, OUTPUT, "输出分类栅格 (bands: %s)" % ", ".join(BAND_ORDER))

    def processAlgorithm(self, parameters, context, feedback):
        data = load_training(self, parameters, context, feedback)
        spec = SimilaritySpec(**sim_kwargs(self, parameters, context))
        model = ThirdLawModel(
            spec, data.X, data.values,
            target_type="categorical",
            extrap_threshold=float(self.parameterAsDouble(parameters, EXTRAP_THRESHOLD, context)),
        )
        labels = data.class_labels or [str(v) for v in model.class_values_]
        feedback.pushInfo("类别 (classes): %s" % ", ".join(str(x) for x in labels))

        out_path = self.parameterAsOutputLayer(parameters, OUTPUT, context)
        progress = Progress(feedback, "分类")
        stats = predict_raster(
            model, data.stack, out_path, nodata=-9999.0,
            max_cells=block_budget(self, parameters, context),
            progress=progress, should_stop=progress.should_stop,
            band_names=BAND_ORDER,
        )
        _report(feedback, stats, model)

        record = self.build_record(
            model=model.info(),
            extra={"outputs": {"raster": out_path},
                   "bands": {b: BAND_MEANING[b] for b in BAND_ORDER},
                   "class_values": [float(v) for v in model.class_values_],
                   "class_labels": [str(x) for x in labels],
                   **{k: v for k, v in stats.items() if k != "output"},
                   "covariates": data.stack.describe(),
                   "nodata": -9999.0},
        )
        self.persist(OUTPUT, out_path, record)
        self.log_record(feedback, record)
        return {OUTPUT: out_path}

    def style_layer(self, layer, output_id, record):
        """Give the class band a categorical palette so the map is readable."""
        try:
            from qgis.core import QgsPalettedRasterRenderer
            from qgis.PyQt.QtGui import QColor

            values = (record.get("run") or {}).get("class_values") or []
            labels = (record.get("run") or {}).get("class_labels") or []
            if not values:
                return None
            classes = []
            n = max(len(values), 1)
            for i, value in enumerate(values):
                hue = (i / n) % 1.0
                color = QColor.fromHsvF(hue, 0.62, 0.92)
                label = str(labels[i]) if i < len(labels) else str(value)
                classes.append(QgsPalettedRasterRenderer.Class(float(value), color, label))
            renderer = QgsPalettedRasterRenderer(layer.dataProvider(), 3, classes)
            layer.setRenderer(renderer)
            layer.triggerRepaint()
        except Exception:
            return None
        return None
