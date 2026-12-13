# -*- coding: utf-8 -*-
"""Compatibility shims for QGIS 3.34 LTR → 4.x (Qt5 / Qt6, PyQt5 / PyQt6).

The plugin targets ``qgisMinimumVersion=3.34`` and ``qgisMaximumVersion=4.99``.
Between those, three things break in ways that are silent at import time but
fatal at runtime:

1. ``QAction`` moved from ``QtWidgets`` to ``QtGui`` in Qt6.
2. Unscoped enum members (``Qt.UserRole``) were removed; Qt6 requires
   ``Qt.ItemDataRole.UserRole``.
3. Several ``QgsProcessingParameter*`` enum holders were re-nested
   (``QgsProcessingParameterNumber.Double`` → ``.Type.Double``).

Everything version-dependent is resolved **once** at import time here, so the
rest of the codebase never branches on Qt version. Keep this module free of
heavy QGIS imports so it can be imported by the headless test runner.
"""

from __future__ import annotations

import logging
import os

_LOGGER = logging.getLogger("Geo3Law")


def log_warning(message):
    """Report a recoverable plugin failure to Python and the QGIS log."""
    text = str(message)
    _LOGGER.warning(text)
    try:
        from qgis.core import Qgis, QgsMessageLog
    except ImportError:
        return
    level = qt_enum(Qgis, "MessageLevel", "Warning", getattr(Qgis, "Warning", None))
    if level is None:
        raise RuntimeError("QGIS warning log level is unavailable")
    QgsMessageLog.logMessage(text, "Geo3Law", level)


# ---------------------------------------------------------------------------
# QGIS version
# ---------------------------------------------------------------------------
try:  # pragma: no cover - only importable inside QGIS
    from qgis.core import Qgis

    QGIS_VERSION = getattr(Qgis, "QGIS_VERSION", "") or ""
except Exception:  # pragma: no cover
    QGIS_VERSION = ""


def qgis_version_tuple():
    """Return ``(major, minor, patch)`` parsed from ``Qgis.QGIS_VERSION``."""
    parts = []
    for chunk in (QGIS_VERSION or "0.0.0").split("."):
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def qgis_at_least(major, minor=0, patch=0):
    v = qgis_version_tuple()
    return v >= (major, minor, patch)


# ---------------------------------------------------------------------------
# Qt / PyQt
# ---------------------------------------------------------------------------
try:  # pragma: no cover
    from qgis.PyQt.QtCore import QT_VERSION_STR
except Exception:  # pragma: no cover
    QT_VERSION_STR = ""


def is_qt6():
    return str(QT_VERSION_STR).split(".")[0] == "6"


#: ``QAction`` lives in ``QtGui`` from Qt6 on, ``QtWidgets`` before that.
try:  # pragma: no cover
    from qgis.PyQt.QtGui import QAction  # noqa: F401
except Exception:  # pragma: no cover
    from qgis.PyQt.QtWidgets import QAction  # noqa: F401


def qt_enum(holder, scoped_name, member, default=None):
    """Resolve ``Qt.UserRole`` (Qt5) or ``Qt.ItemDataRole.UserRole`` (Qt6).

    ``qt_enum(Qt, "ItemDataRole", "UserRole")``
    """
    scope = getattr(holder, scoped_name, None)
    if scope is not None and hasattr(scope, member):
        return getattr(scope, member)
    return getattr(holder, member, default)


# ---------------------------------------------------------------------------
# Processing enum holders
# ---------------------------------------------------------------------------
def number_type(kind):
    """Resolve ``QgsProcessingParameterNumber.<kind>`` across QGIS versions.

    ``kind`` is ``"Double"``, ``"Integer"`` or ``"Distance"``.
    """
    from qgis.core import QgsProcessingParameterNumber as P

    holder = getattr(P, "Type", None)
    if holder is not None and hasattr(holder, kind):
        return getattr(holder, kind)
    return getattr(P, kind)


def output_type(kind):
    """Resolve ``QgsProcessingOutput<Raster|Vector>`` style constants if needed."""
    return kind


def param_flag(kind="Advanced"):
    """``QgsProcessingParameterDefinition.FlagAdvanced`` (3.x) or the QGIS 4 enum."""
    from qgis.core import Qgis

    try:
        from qgis.core import QgsProcessingParameterDefinition as D
    except Exception:  # pragma: no cover
        return 0
    legacy = getattr(D, "Flag" + kind, None)
    if legacy is not None:
        return legacy
    for holder in (getattr(D, "Flag", None), getattr(Qgis, "ProcessingParameterFlag", None)):
        if holder is not None and hasattr(holder, kind):
            return getattr(holder, kind)
    return 0


def source_type(kind="Vector"):
    """``QgsProcessing.TypeVector`` (3.x) → ``Qgis.ProcessingSourceType`` (4.x)."""
    from qgis.core import Qgis, QgsProcessing

    legacy = getattr(QgsProcessing, "Type" + kind, None)
    if legacy is not None:
        return legacy
    holder = getattr(Qgis, "ProcessingSourceType", None)
    if holder is not None and hasattr(holder, kind):
        return getattr(holder, kind)
    return 0


def field_type(kind):
    """Field data type for ``QgsField``: ``QMetaType.Type`` (modern) or ``QVariant``.

    ``kind`` ∈ ``{"int", "long", "double", "string", "bool"}``.

    ``QgsField(name, QVariant.Double)`` has been deprecated since QGIS 3.38 and
    spams a ``DeprecationWarning`` per field per run; the ``QMetaType.Type``
    overload is the supported one and yields the identical enum value
    (Double=6, QString=10, …), so it is preferred whenever it exists. Note that
    Qt6 renamed the member: ``QMetaType.Type.QString``, not ``.String``.
    """
    names = {
        "int": ("Int",),
        "long": ("LongLong",),
        "double": ("Double",),
        "string": ("String", "QString"),
        "bool": ("Bool",),
    }.get(kind, ("String", "QString"))
    try:
        from qgis.PyQt.QtCore import QMetaType
    except ImportError:
        QMetaType = None
    if QMetaType is not None:
        holder = getattr(QMetaType, "Type", QMetaType)
        for name in names:
            if hasattr(holder, name):
                return getattr(holder, name)
    try:
        from qgis.PyQt.QtCore import QVariant
    except ImportError:
        QVariant = None
    if QVariant is not None:
        for name in names:
            if hasattr(QVariant, name):
                return getattr(QVariant, name)
    return names[0]


# ---------------------------------------------------------------------------
# Plugin paths
# ---------------------------------------------------------------------------
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))


def resource_path(*parts):
    return os.path.join(PLUGIN_DIR, "resources", *parts)


def wkb_type(kind="NoGeometry"):
    """``QgsWkbTypes.NoGeometry`` (3.x) → ``QgsWkbTypes.Type.NoGeometry`` (4.x)."""
    from qgis.core import QgsWkbTypes

    legacy = getattr(QgsWkbTypes, kind, None)
    if legacy is not None:
        return legacy
    holder = getattr(QgsWkbTypes, "Type", None)
    if holder is not None and hasattr(holder, kind):
        return getattr(holder, kind)
    return 0


__all__ = [
    "QGIS_VERSION",
    "QT_VERSION_STR",
    "qgis_version_tuple",
    "qgis_at_least",
    "is_qt6",
    "QAction",
    "qt_enum",
    "number_type",
    "param_flag",
    "source_type",
    "field_type",
    "wkb_type",
    "PLUGIN_DIR",
    "resource_path",
]
