# -*- coding: utf-8 -*-
"""04 留一交叉验证 / 05 敏感性分析 — the two honesty operators.

The Third-Law literature has a well-known methodological soft spot: the result
depends on the similarity measure and on the membership/kernel parameters, yet
papers often report a single configuration. These two algorithms make the
dependency measurable:

* ``geo3law_loo_cv`` reports per-sample leave-one-out predictions plus a
  one-row metrics table (machine-readable, so 100 regions can be compared in a
  model/script);
* ``geo3law_sensitivity`` enumerates the configuration grid and returns the
  accuracy surface — the table a reviewer will ask for.
"""

from __future__ import annotations

import numpy as np

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsFeatureSink,
    QgsProcessingParameterString,
)

from .. import params as LEX
from ..compat import qt_enum, wkb_type
from ..core.cv import loo_cv, sensitivity_grid
from ..core.similarity import SimilaritySpec
from ..algorithms.common import (
    BW_LIST,
    FAMILY_SET,
    KERNEL_SET,
    K_LIST,
    METRIC_SET,
    OUTPUT_TABLE,
    Progress,
    add_covariate_params,
    add_enum_multi,
    add_sample_params,
    add_similarity_params,
    add_table_output,
    enum_values,
    fail,
    fields_from,
    load_training,
    sim_kwargs,
)
from .base import Geo3LawAlgorithm

OUTPUT_METRICS = "OUTPUT_METRICS"

SAMPLE_FIELDS = [
    ("obs", "double"), ("pred", "double"), ("resid", "double"),
    ("uncert", "double"), ("sim_max", "double"), ("extrap", "int"),
]

METRIC_FIELDS = [
    ("n", "int"), ("rmse", "double"), ("mae", "double"), ("r2", "double"),
    ("bias", "double"), ("pearson", "double"), ("oa", "double"),
    ("kappa", "double"), ("f1_macro", "double"), ("mean_sim_max", "double"),
    ("k_used", "int"), ("n_classes", "int"), ("fallback_share", "double"),
]


def _num(value, fallback=float("nan")):
    """``None``/NaN-safe float conversion (``0.0 or nan`` would be a bug)."""
    if value is None:
        return fallback
    try:
        out = float(value)
    except (TypeError, ValueError):
        return fallback
    return fallback if np.isnan(out) else out


def _parse_list(text, cast, fallback):
    if text is None or str(text).strip() == "":
        return list(fallback)
    out = []
    for chunk in str(text).replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            out.append(cast(chunk))
        except ValueError:
            fail("无法解析列表项 '%s'，请用逗号分隔" % chunk, "cannot parse list item")
    return out or list(fallback)


class LooCvAlgorithm(Geo3LawAlgorithm):
    """留一交叉验证：逐个剔除样点，用其余样本按地理相似性推断它，评估模型可信度。

    输出两张表：

    * ``OUTPUT_TABLE`` —— 每个样点一行（``obs``, ``pred``, ``resid``, ``uncert``,
      ``sim_max``, ``extrap``），可导出 CSV 做残差空间诊断；
    * ``OUTPUT_METRICS`` —— 一行汇总（``rmse``, ``mae``, ``r2``, ``kappa``, ``oa`` 等），
      便于在批处理/模型里横向比较多个区域。

    这一步的成本是 n×n 相似度，秒级完成，应当成为每次出图前的固定动作。
    """

    ALG_ID = "geo3law_loo_cv"
    OUTPUT_IDS = (OUTPUT_TABLE, OUTPUT_METRICS)

    def displayName(self):
        return LEX.ALG_NAMES["loo_cv"]

    def initAlgorithm(self, config=None):
        add_covariate_params(self)
        add_sample_params(self)
        add_similarity_params(self)
        add_table_output(self, OUTPUT_TABLE, "逐样点交叉验证表 (per-sample LOO table)")
        add_table_output(self, OUTPUT_METRICS, "汇总指标表 (one-row metrics table)")

    def processAlgorithm(self, parameters, context, feedback):
        data = load_training(self, parameters, context, feedback)
        spec = SimilaritySpec(**sim_kwargs(self, parameters, context))
        progress = Progress(feedback, "LOO")

        metrics, pred, unc, sim_max = loo_cv(spec, data.X, data.values,
                                             data.target_type, labels=data.class_labels)

        fields = fields_from(SAMPLE_FIELDS)
        sink, dest = self.parameterAsSink(parameters, OUTPUT_TABLE, context, fields,
                                          wkb_type("NoGeometry"),
                                          QgsCoordinateReferenceSystem())
        if sink is None:
            fail("无法创建输出表", "cannot create the output table")

        obs = np.asarray(data.values, dtype=float)
        extrap = (np.asarray(sim_max) < 0.5).astype(int)
        for i in range(obs.size):
            f = QgsFeature(fields)
            f.setAttributes([float(obs[i]), float(pred[i]),
                             float(pred[i]) - float(obs[i]),
                             float(unc[i]), float(sim_max[i]), int(extrap[i])])
            sink.addFeature(f, qt_enum(QgsFeatureSink, "Flag", "FastInsert"))

        m_fields = fields_from(METRIC_FIELDS)
        m_sink, m_dest = self.parameterAsSink(parameters, OUTPUT_METRICS, context, m_fields,
                                              wkb_type("NoGeometry"),
                                              QgsCoordinateReferenceSystem())
        if m_sink is not None:
            f = QgsFeature(m_fields)
            f.setAttributes([
                int(metrics.get("n", 0) or 0),
                float(metrics.get("rmse", float("nan"))),
                float(metrics.get("mae", float("nan"))),
                float(metrics.get("r2", float("nan"))),
                float(metrics.get("bias", float("nan"))),
                float(metrics.get("pearson", float("nan"))),
                float(metrics.get("oa", float("nan"))),
                float(metrics.get("kappa", float("nan"))),
                float(metrics.get("f1_macro", float("nan"))),
                float(metrics.get("mean_sim_max", float("nan"))),
                int(metrics.get("k_used", 0) or 0),
                int(len(metrics.get("classes", []) or [])),
                float(metrics.get("fallback_share", 0.0) or 0.0),
            ])
            m_sink.addFeature(f, qt_enum(QgsFeatureSink, "Flag", "FastInsert"))

        if data.target_type == "categorical":
            feedback.pushInfo("留一交叉验证 (LOO): n=%d  OA=%.4f  κ=%.4f  macro-F1=%.4f  k=%d"
                              % (metrics.get("n", 0), metrics.get("oa", float("nan")),
                                 metrics.get("kappa", float("nan")),
                                 metrics.get("f1_macro", float("nan")),
                                 metrics.get("k_used", 0)))
        else:
            feedback.pushInfo("留一交叉验证 (LOO): n=%d  RMSE=%.4f  MAE=%.4f  R²=%.4f  bias=%.4f  k=%d"
                              % (metrics.get("n", 0), metrics.get("rmse", float("nan")),
                                 metrics.get("mae", float("nan")), metrics.get("r2", float("nan")),
                                 metrics.get("bias", float("nan")), metrics.get("k_used", 0)))

        fb_share = float(metrics.get("fallback_share", 0.0) or 0.0)
        if fb_share > 0.02:
            feedback.pushWarning(
                "%.0f%% 的样点邻域内没有任何非零权重（带宽小于第 k 近邻距离），"
                "这些点实际退化成了全局均值；本次精度指标包含这部分退化的影响。"
                "建议增大带宽系数或改用 gaussian / exponential 核。 "
                "(%.0f%% of rows fell back to the global mean)"
                % (100 * fb_share, 100 * fb_share))

        record = self.build_record(
            model=spec.describe(),
            extra={"outputs": {"table": dest, "metrics": m_dest},
                   "metrics": {k: (None if isinstance(v, float) and np.isnan(v) else v)
                               for k, v in metrics.items() if k != "f1"},
                   "target_type": data.target_type,
                   "class_labels": data.class_labels},
        )
        self.persist(OUTPUT_METRICS, m_dest, record)
        self.log_record(feedback, record)
        return {OUTPUT_TABLE: dest, OUTPUT_METRICS: m_dest}


SENS_FIELDS = [
    ("rank", "int"), ("family", "text"), ("metric", "text"), ("kernel", "text"),
    ("k", "int"), ("bandwidth_factor", "double"), ("bandwidth_eff", "double"),
    ("aggregate", "text"), ("rmse", "double"), ("mae", "double"), ("r2", "double"),
    ("oa", "double"), ("kappa", "double"), ("f1_macro", "double"),
    ("score", "double"), ("best", "int"), ("fallback_share", "double"),
]


class SensitivityAlgorithm(Geo3LawAlgorithm):
    """枚举"相似度度量 × 核函数 × k × 带宽"的组合，用留一交叉验证打分，输出精度曲面。

    为什么必须做：地理学第三定律的方法学争议集中在"相似度度量与隶属函数的选择会显著
    影响结果"。本算法把这一依赖关系显式化——给定一组组合，返回每组的 LOO 精度，
    并标出最优配置（``best=1``）。把这些数字放进论文附录，比只报一个默认配置更有说服力。

    输入 ``K_LIST`` / ``BW_LIST`` 为逗号分隔列表（如 ``4,8,12,16,24`` / ``0.5,1,2``）；
    度量、核函数、聚合方式用多选框。
    """

    ALG_ID = "geo3law_sensitivity"
    OUTPUT_IDS = (OUTPUT_TABLE,)

    def displayName(self):
        return LEX.ALG_NAMES["sensitivity"]

    def initAlgorithm(self, config=None):
        add_covariate_params(self)
        add_sample_params(self)
        add_similarity_params(self)
        self.addParameter(QgsProcessingParameterString(
            K_LIST, "k 取值列表 (comma separated)", defaultValue="4,8,12,16,24"))
        self.addParameter(QgsProcessingParameterString(
            BW_LIST, "带宽系数列表 (comma separated)", defaultValue="0.5,1,2"))
        add_enum_multi(self, FAMILY_SET, "敏感性分析：相似度族 (families to test)",
                       LEX.FAMILIES, default=[0])
        add_enum_multi(self, METRIC_SET, "敏感性分析：距离度量 (metrics to test)",
                       LEX.METRICS, default=[0])
        add_enum_multi(self, KERNEL_SET, "敏感性分析：核函数 (kernels to test)",
                       LEX.KERNELS, default=[0, 1, 3])
        add_table_output(self, OUTPUT_TABLE, "敏感性分析结果表 (accuracy surface)")

    def processAlgorithm(self, parameters, context, feedback):
        data = load_training(self, parameters, context, feedback)
        base = sim_kwargs(self, parameters, context)
        args = {
            "kernels": enum_values(self, parameters, context, KERNEL_SET, LEX.KERNELS),
            "metrics": enum_values(self, parameters, context, METRIC_SET, LEX.METRICS),
            "families": enum_values(self, parameters, context, FAMILY_SET, LEX.FAMILIES),
            "ks": _parse_list(self.parameterAsString(parameters, K_LIST, context), int, [12]),
            "bandwidth_factors": _parse_list(self.parameterAsString(parameters, BW_LIST, context),
                                             float, [1.0]),
            "aggregates": [base.get("aggregate", "weighted_mean")],
        }
        n_combo = (len(args["families"]) * len(args["kernels"]) * len(args["metrics"])
                   * len(args["ks"]) * len(args["bandwidth_factors"]))
        # A bandwidth factor of 0 or a negative value silently collapses every
        # kernel to a delta function: 100 % of rows fall back to the global mean
        # and the table reports R² ≈ -0.01 for every combination. That is not a
        # result, so reject it with the offending values instead.
        bad_k = [k for k in args["ks"] if int(k) < 1]
        bad_bw = [b for b in args["bandwidth_factors"]
                  if not np.isfinite(b) or float(b) < 1e-6]
        if bad_k:
            fail("k 列表含非法值 %s：k 必须 ≥ 1" % bad_k,
                 "K_LIST must contain integers >= 1")
        if bad_bw:
            fail("带宽系数列表含非法值 %s：必须 ≥ 1e-6（0 会让所有核退化为 δ 函数，"
                 "全部像元回退到全局均值；对话框的最小值是 0.01）" % bad_bw,
                 "BW_LIST must be >= 1e-6; 0 collapses every kernel to a delta")
        feedback.pushInfo("组合数 (combinations): %d" % n_combo)

        progress = Progress(feedback, "敏感性")
        rows = sensitivity_grid(base, data.X, data.values, data.target_type,
                                progress=progress, should_stop=progress.should_stop, **args)
        if not rows:
            fail("敏感性分析没有产生有效组合", "no valid combination")

        fields = fields_from(SENS_FIELDS)
        sink, dest = self.parameterAsSink(parameters, OUTPUT_TABLE, context, fields,
                                          wkb_type("NoGeometry"),
                                          QgsCoordinateReferenceSystem())
        if sink is None:
            fail("无法创建输出表", "cannot create the output table")

        score_key = "oa" if data.target_type == "categorical" else "r2"
        for i, row in enumerate(rows, start=1):
            score = row.get(score_key)
            f = QgsFeature(fields)
            f.setAttributes([
                i, str(row.get("family", "")), str(row.get("metric", "")),
                str(row.get("kernel", "")), int(row.get("k", 0)),
                _num(row.get("bandwidth_factor"), 0.0),
                _num(row.get("bandwidth_effective")),
                str(row.get("aggregate", "")),
                _num(row.get("rmse")), _num(row.get("mae")),
                _num(row.get("r2")), _num(row.get("oa")),
                _num(row.get("kappa")), _num(row.get("f1_macro")),
                _num(score), 1 if i == 1 else 0,
                _num(row.get("fallback_share"), 0.0),
            ])
            sink.addFeature(f, qt_enum(QgsFeatureSink, "Flag", "FastInsert"))
        feedback.pushInfo("前 5 个配置 (top 5 configurations):")
        for row in rows[:5]:
            feedback.pushInfo("  %-10s %-11s %-11s k=%2d bw=%.2f → %s=%.4f"
                              % (row.get("family"), row.get("metric"), row.get("kernel"),
                                 int(row.get("k", 0)), _num(row.get("bandwidth_factor"), 1.0),
                                 score_key, _num(row.get(score_key))))

        best_fb = _num(rows[0].get("fallback_share"), 0.0)
        if best_fb > 0.02:
            feedback.pushWarning(
                "最优配置有 %.0f%% 的样点退化为全局均值，其精度不能代表相似度模型；"
                "请把 gaussian / exponential 核纳入候选，或把 BW_LIST 的下界提高到 1。 "
                "(best configuration falls back on %.0f%% of rows)"
                % (100 * best_fb, 100 * best_fb))

        spread = [r.get(score_key) for r in rows
                  if r.get(score_key) is not None
                  and not (isinstance(r.get(score_key), float) and np.isnan(r.get(score_key)))]
        if spread:
            lo, hi = float(min(spread)), float(max(spread))
            feedback.pushInfo("%s 变化幅度 (spread): %.4f – %.4f  (Δ=%.4f)"
                              % (score_key, lo, hi, hi - lo))
            if hi - lo > 0.1:
                feedback.pushWarning(
                    "同一份数据在不同相似度配置下相差 %.3f，说明结果对该选择高度敏感；"
                    "请在论文中报告这一区间，而不是只报最优值。 (high sensitivity)"
                    % (hi - lo))

        record = self.build_record(
            model=base,
            extra={"outputs": {"table": dest}, "target_type": data.target_type,
                   "score": score_key, "combinations": len(rows),
                   "best": rows[0] if rows else None},
        )
        self.persist(OUTPUT_TABLE, dest, record)
        self.log_record(feedback, record)
        return {OUTPUT_TABLE: dest}
