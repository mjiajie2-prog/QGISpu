# -*- coding: utf-8 -*-
"""Geo3Law — 地理学第三定律工具 (Third Law of Geography toolkit for QGIS).

Plugin entry point. QGIS calls :func:`classFactory` and hands us ``iface``.
Heavy imports stay inside the factory so that ``import geo3law.core.selftest``
works in a plain interpreter (used by CI and by ``qgis_process``).
"""

from __future__ import annotations

__version__ = "0.1.4"
__author__ = "Geo3Law Contributors"
__license__ = "GPL-2.0-or-later"


def classFactory(iface):  # noqa: N802 (QGIS API name)
    """Instanciate the plugin. Imported lazily to keep import cost ~0."""
    from .plugin import Geo3LawPlugin

    return Geo3LawPlugin(iface)


def provider_class():
    """Used by ``hasProcessingProvider=yes`` discovery and by tests."""
    from .provider import Geo3LawProvider

    return Geo3LawProvider


__all__ = ["classFactory", "provider_class", "__version__"]
