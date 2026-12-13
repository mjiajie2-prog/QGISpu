# -*- coding: utf-8 -*-
"""00 内置自检 — run the correctness assertions from inside QGIS.

Deliberately input-free: it can be executed from a model, from
``qgis_process run geo3law:geo3law_selftest``, or from CI, and it prints the
actual measured value next to the reference for every case. Publishing this
table (docs/validation.md) is the cheapest possible way to earn trust, and the
cheapest possible way to notice that a QGIS/numpy upgrade changed something.
"""

from __future__ import annotations

from qgis.core import QgsCoordinateReferenceSystem, QgsFeature, QgsFeatureSink

from ..compat import qt_enum, wkb_type
from ..core.selftest import CASES, run_all, summary
from .base import Geo3LawAlgorithm
from .common import OUTPUT_TABLE, Progress, add_table_output, fail, fields_from

TEST_FIELDS = [
    ("test", "text"), ("title", "text"), ("passed", "int"),
    ("value", "double"), ("reference", "double"), ("tolerance", "double"),
    ("detail", "text"),
]


class SelfTestAlgorithm(Geo3LawAlgorithm):
    """运行 19 项内置算法断言（最近邻恒等、分块一致、马氏退化、隶属度≡核函数、
    并列取集合、文本标签指标、分块留一、采样设计度量感知、非有限输入拒绝等）。

    无需任何输入数据。输出一张表：``test``, ``title``, ``passed``, ``value``,
    ``reference``, ``tolerance``, ``detail``。

    这些断言只依赖 numpy/scipy，因此同一套用例可以在 QGIS 外运行
    （``python -m geo3law.core.selftest``），用于持续集成对比。
    """

    ALG_ID = "geo3law_selftest"
    OUTPUT_IDS = (OUTPUT_TABLE,)

    def displayName(self):
        from .. import params as LEX
        return LEX.ALG_NAMES["selftest"]

    def initAlgorithm(self, config=None):
        add_table_output(self, OUTPUT_TABLE, "自检结果表 (self-test results)")

    def processAlgorithm(self, parameters, context, feedback):
        progress = Progress(feedback, "自检")
        results = run_all(progress=progress, should_stop=progress.should_stop)

        fields = fields_from(TEST_FIELDS)
        sink, dest = self.parameterAsSink(parameters, OUTPUT_TABLE, context, fields,
                                          wkb_type("NoGeometry"),
                                          QgsCoordinateReferenceSystem())
        if sink is None:
            fail("无法创建输出表", "cannot create the output table")

        for r in results:
            f = QgsFeature(fields)
            f.setAttributes([
                r["name"], r["title"], 1 if r["passed"] else 0,
                _nan(r["value"]), _nan(r["reference"]), float(r["tolerance"]),
                r["detail"],
            ])
            sink.addFeature(f, qt_enum(QgsFeatureSink, "Flag", "FastInsert"))

        s = summary(results)
        for r in results:
            feedback.pushInfo("[%s] %-28s %s" % ("PASS" if r["passed"] else "FAIL",
                                                 r["name"], r["title"]))
            if not r["passed"]:
                feedback.pushInfo("       value=%r reference=%r tol=%r"
                                  % (r["value"], r["reference"], r["tolerance"]))
        feedback.pushInfo("自检结果 (self-test): %d/%d passed" % (s["passed"], s["total"]))
        if not s["ok"]:
            feedback.reportError("自检未全部通过 (%d 项失败)，请勿在论文/决策中使用当前结果。"
                                 % s["failed"], fatalError=False)

        record = self.build_record(extra={"outputs": {"table": dest},
                                          "total": s["total"], "passed": s["passed"],
                                          "failed": s["failed"],
                                          "cases": [r["name"] for r in results]})
        self.persist(OUTPUT_TABLE, dest, record)
        return {OUTPUT_TABLE: dest}


def _nan(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


__all__ = ["SelfTestAlgorithm", "CASES"]
