# -*- coding: utf-8 -*-
"""01 相似度图层 — how similar is every pixel to the nearest sample?

This is the diagnostic that should be run *before* any prediction: it answers
"do I even have samples where I want to predict?", which is the question the
Third-Law literature answers with the concept of 环境相似度 / area of
applicability.
"""

from __future__ import annotations

from .. import params as LEX
from ..core.engine import ThirdLawModel, similarity_raster
from ..core.similarity import SimilaritySpec
from .base import Geo3LawAlgorithm
from .common import (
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


class SimilarityRasterAlgorithm(Geo3LawAlgorithm):
    """计算每个像元与样点集合的**地理环境相似度**，用于判断"该位置是否有可用的相似样本"。

    输出两个波段（语义化字段名）：

    * ``sim_max`` —— 到最近样点的相似度。低值区说明该像元落在样本协变量空间之外，属外推区。
    * ``sim_mean`` —— top-k 邻域的平均相似度。低值说明局部样本稀疏。

    这是所有推断之前应当先看的图层：如果目标区域的 ``sim_max`` 中位数远低于样本区，
    后续预测结果不应被无条件信任。

    用法：选协变量栅格（同格网）→ 选样点图层（无需目标字段）→ 运行。
    """

    ALG_ID = "geo3law_similarity"
    OUTPUT_IDS = (OUTPUT,)

    def displayName(self):
        return LEX.ALG_NAMES["similarity_raster"]

    def initAlgorithm(self, config=None):
        add_covariate_params(self)
        add_sample_params(self, with_field=False, with_target=False)
        add_similarity_params(self)
        add_raster_output(self, OUTPUT,
                          "输出相似度栅格 (bands: sim_max, sim_mean)")

    def processAlgorithm(self, parameters, context, feedback):
        data = load_training(self, parameters, context, feedback, need_field=False)
        spec = SimilaritySpec(**sim_kwargs(self, parameters, context))
        feedback.pushInfo("相似度配置 (spec): %s" % spec.describe())

        model = ThirdLawModel(spec, data.X, None)
        out_path = self.parameterAsOutputLayer(parameters, OUTPUT, context)
        progress = Progress(feedback, "相似度")

        stats = similarity_raster(
            model, data.stack, out_path,
            max_cells=block_budget(self, parameters, context),
            progress=progress, should_stop=progress.should_stop,
        )

        q = stats.get("sim_max_quantiles") or {}
        feedback.pushInfo("sim_max 分位数 (quantiles): p05=%.3f  p50=%.3f  p95=%.3f"
                          % (q.get("p05", 0), q.get("p50", 0), q.get("p95", 0)))
        if q.get("p50", 1.0) < 0.5:
            feedback.pushWarning(
                "注意：全域 sim_max 中位数低于 0.5，说明大部分区域缺少相似样点；"
                "建议补充样本或扩大带宽 (median sim_max < 0.5).")

        record = self.build_record(
            model=model.info(),
            extra={"outputs": {"raster": out_path}, "k": spec.k,
                   "sim_max_quantiles": q,
                   "pixels": [data.stack.width, data.stack.height],
                   "covariates": data.stack.describe()},
        )
        self.persist(OUTPUT, out_path, record)
        self.log_record(feedback, record)
        return {OUTPUT: out_path}
