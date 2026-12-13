# -*- coding: utf-8 -*-
"""The Processing provider — one stop for every Geo3Law operator."""

from __future__ import annotations

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from .algorithms.alg_design import RepresentAlgorithm, SamplingAlgorithm
from .algorithms.alg_predict import ClassifyAlgorithm, PredictAlgorithm
from .algorithms.alg_selftest import SelfTestAlgorithm
from .algorithms.alg_similarity import SimilarityRasterAlgorithm
from .algorithms.alg_validate import LooCvAlgorithm, SensitivityAlgorithm
from .compat import resource_path

PROVIDER_ID = "geo3law"

#: Order here is the order in the toolbox — diagnosis → inference → QC → design.
ALGORITHM_CLASSES = [
    SelfTestAlgorithm,
    SimilarityRasterAlgorithm,
    PredictAlgorithm,
    ClassifyAlgorithm,
    LooCvAlgorithm,
    SensitivityAlgorithm,
    RepresentAlgorithm,
    SamplingAlgorithm,
]


class Geo3LawProvider(QgsProcessingProvider):
    """Registers eight algorithms; loadable from models and ``qgis_process``."""

    def __init__(self):
        super().__init__()
        self._algorithms = []

    def id(self):
        return PROVIDER_ID

    def name(self):
        return "Geo3Law — 地理学第三定律工具"

    def longDescription(self):
        return ("基于地理学第三定律（地理相似性）的推断、质控与采样设计工具。"
                "Similarity-based inference after Zhu et al. (2018).")

    def icon(self):
        return QIcon(resource_path("icon.svg"))

    def loadAlgorithms(self, *args, **kwargs):
        # ``*args`` keeps this callable from both QGIS 3 (no arguments) and
        # QGIS 4, where the signature changed.
        self._algorithms = []
        for cls in ALGORITHM_CLASSES:
            alg = cls()
            self._algorithms.append(alg)
            self.addAlgorithm(alg)

    def supportsNonFileBasedOutput(self):
        return False

    def supportedOutputRasterLayerExtensions(self):
        return ["tif", "tiff"]

    def canBeActivated(self):
        try:
            import numpy  # noqa: F401
        except Exception:
            return False
        return True


_INSTANCE = None


def provider():
    """Process-wide provider instance.

    ``QgsProcessingRegistry.addProvider()`` does **not** take ownership in
    PyQGIS, so ``addProvider(Geo3LawProvider())`` lets Python garbage-collect
    the object and leaves a dangling entry in the registry — the next
    ``createAlgorithmById()`` then fails with the unhelpful
    ``Error creating algorithm from createInstance()``. Caching the instance
    here makes the one-liner safe:

        QgsApplication.processingRegistry().addProvider(provider())
    """
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = Geo3LawProvider()
    return _INSTANCE


__all__ = ["Geo3LawProvider", "ALGORITHM_CLASSES", "PROVIDER_ID", "provider"]
