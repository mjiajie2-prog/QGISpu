# -*- coding: utf-8 -*-
"""06 代表性评分 / 07 相似性采样设计 — the "which samples matter" pair.

Both algorithms exploit a property that is specific to similarity-based
inference: *a sample's importance is how often it is among the k most similar
samples of the prediction domain*. Because each pixel contributes exactly ``k``
seats, ``Σ rep_score == k``, so the scores are directly comparable across
regions and sample sizes.

* ``geo3law_represent`` scores an existing sample set — the fastest way to find
  redundant (``nn_sim ≈ 1``) and never-used (``rep_score = 0``) sites;
* ``geo3law_sampling`` designs a new set by greedy maximin (k-centre) filling,
  which is the objective the Third Law implies: every prediction location
  should have a genuinely similar sample.
"""

from __future__ import annotations

import numpy as np

from qgis.core import (
    QgsFeature,
    QgsFeatureRequest,
    QgsFeatureSink,
    QgsField,
)

from .. import params as LEX
from ..compat import field_type, qt_enum
from ..core.design import (
    coverage as _coverage_z,
    greedy_maximin,
    min_dist_to_set,
    representativeness,
    sample_diagnostics,
    spread as _spread_z,
)
from ..core.engine import ThirdLawModel
from ..core.similarity import SimilaritySpec, distance_block
from .base import Geo3LawAlgorithm
from .common import (
    N_SELECT,
    OUTPUT_VECTOR,
    START_MODE,
    START_MODES,
    Progress,
    add_covariate_params,
    add_number,
    add_enum,
    add_sample_params,
    add_similarity_params,
    block_budget,
    enum_value,
    fail,
    load_training,
    sim_kwargs,
)
from qgis.core import QgsProcessingParameterFeatureSink
from ..compat import source_type


def _coverage(Z, idx_list, metric="euclidean", cov_inv=None):
    """Backwards-compatible wrapper: median distance of non-selected sites."""
    return _coverage_z(Z, idx_list, metric, cov_inv)


def _spread(Z, idx_list, metric="euclidean", cov_inv=None):
    return _spread_z(Z, idx_list, metric, cov_inv)


def _vector_output(alg, name, description):
    return alg.addParameter(QgsProcessingParameterFeatureSink(
        name, description, type=source_type("Vector"), createByDefault=True))


class RepresentAlgorithm(Geo3LawAlgorithm):
    """给每个样点打分：它在多大比例的推断位置上属于"最相似的 k 个样本"。

    输出字段（语义化）：

    * ``rep_score`` —— 代表性，取值 0–1；全部样点之和等于 k。``rep_score=0`` 表示该点
      从未进入任何像元的邻域，属于冗余样本。
    * ``used_pixels`` —— 该点进入邻域的像元数。
    * ``nn_sim`` —— 与最近**其他**样点的相似度；接近 1 说明与其他点几乎重复。
    * ``crowd`` —— 与全部其他样点的平均相似度；高值表示位于密集簇中心。
    * ``rare`` —— ``nn_sim`` 低于 0.3 时为 1，标记孤立/独特样点（外推依赖点）。

    用途：野外采样复核、剔除冗余点、给论文的采样设计一节提供定量依据。
    """

    ALG_ID = "geo3law_represent"
    OUTPUT_IDS = (OUTPUT_VECTOR,)

    def displayName(self):
        return LEX.ALG_NAMES["represent"]

    def initAlgorithm(self, config=None):
        add_covariate_params(self)
        add_sample_params(self, with_field=False, with_target=False)
        add_similarity_params(self)
        _vector_output(self, OUTPUT_VECTOR,
                       "输出样点评分图层 (samples + rep_score / nn_sim / crowd)")

    def processAlgorithm(self, parameters, context, feedback):
        data = load_training(self, parameters, context, feedback, need_field=False)
        spec = SimilaritySpec(**sim_kwargs(self, parameters, context))
        model = ThirdLawModel(spec, data.X, None)

        progress = Progress(feedback, "代表性")
        counts, n_pixels = representativeness(
            model, data.stack,
            max_cells=block_budget(self, parameters, context),
            progress=progress, should_stop=progress.should_stop)
        rep = counts / float(n_pixels) if n_pixels else np.zeros_like(counts, dtype=float)
        diag = sample_diagnostics(spec, data.X)

        out_fields = data.source.fields()
        out_fields.append(QgsField("rep_score", field_type("double")))
        out_fields.append(QgsField("used_pixels", field_type("long")))
        out_fields.append(QgsField("nn_sim", field_type("double")))
        out_fields.append(QgsField("crowd", field_type("double")))
        out_fields.append(QgsField("mean_sim", field_type("double")))
        out_fields.append(QgsField("rare", field_type("int")))

        sink, dest = self.parameterAsSink(parameters, OUTPUT_VECTOR, context, out_fields,
                                          data.source.wkbType(), data.source.sourceCrs())
        if sink is None:
            fail("无法创建输出图层", "cannot create the output layer")

        scores = {}
        for i, fid in enumerate(data.feat_ids):
            scores[int(fid)] = (float(rep[i]), int(counts[i]), float(diag["nn_sim"][i]),
                                float(diag["crowd"][i]), float(diag["mean_sim"][i]),
                                1 if diag["nn_sim"][i] < 0.3 else 0)

        request = QgsFeatureRequest()
        for feat in data.source.getFeatures(request):
            out = QgsFeature(out_fields)
            out.setGeometry(feat.geometry())
            extra = scores.get(feat.id(), (None, None, None, None, None, None))
            out.setAttributes(list(feat.attributes()) + list(extra))
            sink.addFeature(out, qt_enum(QgsFeatureSink, "Flag", "FastInsert"))

        unused = int(np.count_nonzero(counts == 0))
        feedback.pushInfo("像元数 (pixels): %d   k=%d   Σrep_score=%.3f"
                          % (n_pixels, spec.k, float(rep.sum())))
        feedback.pushInfo("从未被使用 (never used): %d / %d 个样点" % (unused, counts.size))
        feedback.pushInfo("nn_sim 中位数 (median duplicate risk): %.3f"
                          % float(np.median(diag["nn_sim"])))
        if unused:
            feedback.pushWarning(
                "%d 个样点从未进入任何像元的 top-k 邻域，其野外工作量可以被省略或"
                "合并到邻近点 (redundant samples)." % unused)

        record = self.build_record(
            model=model.info(),
            extra={"outputs": {"vector": dest}, "pixels": int(n_pixels),
                   "never_used": unused, "sum_rep_score": float(rep.sum()),
                   "covariates": data.stack.describe()},
        )
        self.persist(OUTPUT_VECTOR, dest, record)
        self.log_record(feedback, record)
        return {OUTPUT_VECTOR: dest}


class SamplingAlgorithm(Geo3LawAlgorithm):
    """在候选样点中挑选空间覆盖最优的子集（贪心 maximin / k-centre）。

    目标：让每个推断位置都能找到一个"确实相似"的样本。贪心 maximin 是最小化
    最大最近邻距离的 2-近似算法，也是第三定律对采样设计的自然要求。

    输出字段：``selected``(1/0)、``select_order``(选中顺序，0=未选)、
    ``min_dist``(到已选集合的最小标准化环境距离，被选点恒为 0)、
    ``cover_gain``(被选点加入时填补的最大空白距离，越大说明越关键；未选点为 NULL)。

    典型用法：先用手头全部候选点跑一次，得到一个 30–60 点的推荐采样方案；
    出图后再跑"06 代表性评分"检查每个被选点的实际使用强度。
    """

    ALG_ID = "geo3law_sampling"
    OUTPUT_IDS = (OUTPUT_VECTOR,)

    def displayName(self):
        return LEX.ALG_NAMES["sampling"]

    def initAlgorithm(self, config=None):
        add_covariate_params(self)
        add_sample_params(self, with_field=False, with_target=False)
        add_similarity_params(self)
        add_number(self, N_SELECT, "选取样本数 (number of samples to select)",
                   default=30, minimum=2, decimals=0)
        add_enum(self, START_MODE, "起始点策略 (seed strategy)", START_MODES, default=0)
        _vector_output(self, OUTPUT_VECTOR,
                       "输出采样方案 (candidates + selected / select_order)")

    def processAlgorithm(self, parameters, context, feedback):
        data = load_training(self, parameters, context, feedback, need_field=False)
        n_select = int(self.parameterAsInt(parameters, N_SELECT, context))
        start = enum_value(self, parameters, context, START_MODE, START_MODES)
        if n_select >= data.X.shape[0]:
            fail("选取数 %d 不小于候选点数 %d" % (n_select, data.X.shape[0]),
                 "n_select must be smaller than the candidate count")

        spec = SimilaritySpec(**sim_kwargs(self, parameters, context))
        spec.fit(data.X)
        Z = spec.transform(data.X)
        metric, cov_inv = spec.metric, spec.cov_inv_

        order = greedy_maximin(data.X, n_select, start=start, spec=spec)
        selected = set(order)

        # min distance to the already-selected set (cumulative), for reporting.
        # Computed step by step against the newly added point only: the old code
        # built the full n × n matrix here purely to index one column at a time.
        min_dist = np.full(data.X.shape[0], np.inf)
        step_dist = {}
        chosen = []
        for idx in order:
            d_new = distance_block(Z[idx:idx + 1], Z, metric, cov_inv).ravel()
            step_dist[idx] = float(d_new.max()) if not chosen else float(min_dist[idx])
            np.minimum(min_dist, d_new, out=min_dist)
            chosen.append(idx)
        final_min = min_dist_to_set(Z, order, metric, cov_inv)

        out_fields = data.source.fields()
        out_fields.append(QgsField("selected", field_type("int")))
        out_fields.append(QgsField("select_order", field_type("int")))
        out_fields.append(QgsField("min_dist", field_type("double")))
        out_fields.append(QgsField("cover_gain", field_type("double")))

        sink, dest = self.parameterAsSink(parameters, OUTPUT_VECTOR, context, out_fields,
                                          data.source.wkbType(), data.source.sourceCrs())
        if sink is None:
            fail("无法创建输出图层", "cannot create the output layer")

        order_of = {int(fid): 0 for fid in data.feat_ids}
        for rank, idx in enumerate(order, start=1):
            order_of[int(data.feat_ids[idx])] = rank
        dist_of = {int(data.feat_ids[i]): float(final_min[i])
                   for i in range(data.X.shape[0])}
        cover_of = {int(data.feat_ids[idx]): step_dist.get(idx, 0.0) for idx in order}

        for feat in data.source.getFeatures(QgsFeatureRequest()):
            out = QgsFeature(out_fields)
            out.setGeometry(feat.geometry())
            fid = feat.id()
            rank = order_of.get(fid, 0)
            out.setAttributes(list(feat.attributes()) + [
                1 if rank else 0, rank,
                dist_of.get(fid, None),
                cover_of.get(fid) if rank else None,
            ])
            sink.addFeature(out, qt_enum(QgsFeatureSink, "Flag", "FastInsert"))

        after = _coverage(Z, order, metric, cov_inv)
        spread = _spread(Z, order, metric, cov_inv)
        rng = np.random.default_rng(20240101)
        n_cand = data.X.shape[0]
        draws = [rng.choice(n_cand, len(order), replace=False).tolist()
                 for _ in range(20)]
        random_cov = float(np.mean([_coverage(Z, d, metric, cov_inv) for d in draws]))
        random_spread = float(np.mean([_spread(Z, d, metric, cov_inv) for d in draws]))
        gain = (1.0 - after / random_cov) * 100 if random_cov > 0 else 0.0
        gain_spread = (spread / random_spread - 1.0) * 100 if random_spread > 0 else 0.0

        feedback.pushInfo("选中 %d 个候选点 (selected %d of %d)"
                          % (len(order), n_select, data.X.shape[0]))
        feedback.pushInfo("① 空间覆盖 (未选点到最近已选点的距离中位数，越小越好):")
        feedback.pushInfo("     随机子集 (random, 20 draws): %.4f" % random_cov)
        feedback.pushInfo("     maximin 选中集:             %.4f  → 改善 %.1f%%"
                          % (after, gain))
        feedback.pushInfo("② 样点冗余度 (选中点相互最近距离中位数，越大越不重复):")
        feedback.pushInfo("     随机子集: %.4f" % random_spread)
        feedback.pushInfo("     maximin:  %.4f  → 提高 %.1f%%" % (spread, gain_spread))
        feedback.pushInfo("提示：用 '06 代表性评分' 复核这些点的实际使用强度。")

        record = self.build_record(
            model=spec.describe(),
            extra={"outputs": {"vector": dest}, "n_select": n_select,
                   "start_mode": start, "order": [int(i) for i in order],
                   "coverage_random": random_cov, "coverage_selected": after,
                   "gain_vs_random_pct": gain,
                   "spread_selected": spread, "spread_random": random_spread,
                   "spread_gain_pct": gain_spread},
        )
        self.persist(OUTPUT_VECTOR, dest, record)
        self.log_record(feedback, record)
        return {OUTPUT_VECTOR: dest}
