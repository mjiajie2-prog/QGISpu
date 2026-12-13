# -*- coding: utf-8 -*-
"""Common base class for the Geo3Law algorithms.

Responsibilities kept here (and only here):

* naming/grouping/icon so the toolbox reads as one product;
* recording the provenance dict per output and attaching it to the layer in
  ``postProcessAlgorithm`` — the single place where "参数写进图层元数据"
  happens, for all algorithms;
* a ``style_layer`` hook so raster outputs get a sensible default renderer
  instead of a grey stretch that hides the extrapolation mask.
"""

from __future__ import annotations

import os

from qgis.core import QgsProcessingAlgorithm
from qgis.PyQt.QtGui import QIcon

from .. import __version__
from ..compat import log_warning, resource_path
from ..core import meta as META
from .common import ALG_GROUP, ALG_GROUP_ID


class Geo3LawAlgorithm(QgsProcessingAlgorithm):
    ALG_ID = "geo3law_base"
    OUTPUT_IDS = ()
    ICON_NAME = "icon.svg"

    def __init__(self):
        super().__init__()
        self._records = {}

    # -- identity ---------------------------------------------------------
    def name(self):
        return self.ALG_ID

    def group(self):
        return ALG_GROUP

    def groupId(self):
        return ALG_GROUP_ID

    def icon(self):
        return QIcon(resource_path(self.ICON_NAME))

    def createInstance(self):
        return type(self)()

    def tr(self, string):
        # The UI ships Chinese-first strings with English in parentheses and no
        # compiled .qm files, so identity is the honest implementation.
        return string

    def helpUrl(self):
        return "https://geo3law.github.io/algorithms.html#%s" % self.name()

    def shortHelpString(self):
        doc = (type(self).__doc__ or "").strip()
        return doc or self.displayName()

    # -- provenance -------------------------------------------------------
    def remember(self, output_id, record):
        self._records[output_id] = record

    def build_record(self, algorithm=None, model=None, extra=None):
        return META.build_record(algorithm or self.name(), model_info=model,
                                 extra=extra, version=__version__)

    def log_record(self, feedback, record):
        if feedback is None or record is None:
            return
        feedback.pushInfo("—" * 30)
        for line in META.describe_for_log(record):
            feedback.pushInfo(line)
        feedback.pushInfo("—" * 30)

    def save_record(self, output_path, record):
        """Write the JSON sidecar; returns its path (or None)."""
        if not output_path:
            return None
        return META.write_sidecar(output_path, record)

    def persist(self, output_id, path, record):
        """Attach provenance to an output that was just written.

        Three layers, because each one fails differently:
        sidecar JSON (survives everything but can be separated from the data),
        in-file GDAL metadata (travels with the file, readable by gdalinfo),
        and — in the GUI — QgsLayerMetadata on the live layer.
        """
        self.remember(output_id, record)
        if not path or not record:
            return record
        if os.path.exists(str(path)):
            if META.write_sidecar(path, record) is None:
                log_warning("Could not write Geo3Law provenance sidecar: %s" % path)
            if not META.embed_file_metadata(path, record):
                log_warning("Could not embed Geo3Law provenance metadata: %s" % path)
        return record

    # -- QGIS hooks -------------------------------------------------------
    def postProcessAlgorithm(self, context, model):
        for out_id in self.OUTPUT_IDS:
            record = self._records.get(out_id)
            if not record:
                continue
            layer = None
            layer = context.getMapLayer(out_id)
            if layer is not None:
                META.annotate_layer(
                    layer, record,
                    title="Geo3Law · %s" % self.displayName(),
                    abstract=record.get("model_summary", ""),
                )
                try:
                    self.style_layer(layer, out_id, record)
                except Exception as exc:
                    log_warning("Could not style output layer %s: %s" % (out_id, exc))
            path = getattr(layer, "source", lambda: None)() if layer is not None else None
            if path:
                if self.save_record(path, record) is None:
                    log_warning("Could not write Geo3Law provenance sidecar: %s" % path)
        return {}

    def style_layer(self, layer, output_id, record):
        """Hook: default symbology. Overridden where it matters."""
        return None
