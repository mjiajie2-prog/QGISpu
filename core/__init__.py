# -*- coding: utf-8 -*-
"""Pure-``numpy`` computation core — importable without QGIS.

Sub-modules
-----------
similarity  distances, kernels, membership functions, top-k, weighting
engine      fitted model + block-wise raster mapping
raster      GDAL windowed read / point sampling / block write
cv          leave-one-out CV and the sensitivity grid
design      representativeness and space-filling sample selection
metrics     accuracy metrics (no scikit-learn dependency)
selftest    twelve built-in correctness assertions
meta        parameter provenance written into layer metadata
"""

from __future__ import annotations

__all__ = ["similarity", "engine", "raster", "cv", "design", "metrics", "selftest", "meta"]
