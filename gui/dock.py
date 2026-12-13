# -*- coding: utf-8 -*-
"""The guided Dock panel.

Design brief: *GeoStats Lab proved that a pure-Processing plugin goes unnoticed,
while a pure-GUI plugin cannot be automated — so ship both*. This panel is the
"both" half: a five-step workflow that writes exactly the same parameter set as
the algorithms, and exposes a one-click hand-off to the Processing dialog
(plus import/export of the parameter JSON, so a panel session can be replayed
in a model or in ``qgis_process``).

Steps
-----
① 数据  covariates + samples + target field
② 模型  similarity family / metric / kernel / k / bandwidth
③ 运行  LOO check → map
④ 质控  sensitivity, representativeness, self-test
⑤ 复现  parameter JSON + jump to the equivalent algorithm

Heavy work runs in a ``QgsTask``; sample reading stays on the main thread
because it touches ``QgsVectorLayer`` (a few thousand points, sub-second).
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile
import traceback

from qgis.core import (
    QgsApplication,
    QgsFeature,
    QgsFields,
    QgsField,
    QgsMapLayer,
    QgsProject,
    QgsRasterLayer,
    QgsTask,
    QgsVectorFileWriter,
    QgsVectorLayer,
)
from qgis.gui import QgsDockWidget, QgsFieldComboBox, QgsMapLayerComboBox
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from .. import params as LEX
from ..compat import field_type, log_warning, qt_enum
from ..core import meta as META
from ..core import qgis_io as qio
from ..core.cv import loo_cv, sensitivity_grid
from ..core.design import representativeness, sample_diagnostics
from ..core.engine import ThirdLawModel, predict_raster
from ..core.raster import RasterStack
from ..core.selftest import run_all as run_selftests, summary as selftest_summary
from ..core.similarity import SimilaritySpec

USER_ROLE = qt_enum(Qt, "ItemDataRole", "UserRole")
#: Band count of the covariate item. 0.1.2 re-derived it by regexing the item
#: text, and the loader rewrote that text as "(1 波段)" — so reloading a saved
#: session silently turned a 3-band raster into three copies of band 1.
BAND_ROLE = int(USER_ROLE) + 1


def _compact(widget):
    """Keep long bilingual labels from forcing a horizontal scrollbar."""
    widget.setSizeAdjustPolicy(qt_enum(QComboBox, "SizeAdjustPolicy",
                                       "AdjustToMinimumContentsLengthWithIcon", 0))
    widget.setMinimumContentsLength(8)
    # ``Ignored`` horizontal policy is what actually stops a combo from
    # claiming its full text width and pushing the panel into a scrollbar.
    widget.setSizePolicy(qt_enum(QSizePolicy, "Policy", "Ignored"),
                         qt_enum(QSizePolicy, "Policy", "Fixed"))
    widget.setMinimumWidth(96)
    return widget


# ---------------------------------------------------------------------------
class ComputeTask(QgsTask):
    """Thin ``QgsTask`` wrapper: the payload is a plain callable."""

    def __init__(self, description, payload):
        super().__init__(description, qt_enum(QgsTask, "Flag", "CanCancel"))
        self._payload = payload
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self._payload(self)
            return True
        except Exception as exc:  # noqa: BLE001 - report everything to the panel
            self.error = "%s: %s" % (type(exc).__name__, exc)
            self.error_trace = traceback.format_exc()
            return False


def _button_grid(items, columns=2):
    """Buttons in a 2-column grid: a 1×4 row forces a ~420 px minimum width."""
    holder = QWidget()
    grid = QGridLayout(holder)
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(4)
    for i, (text, slot) in enumerate(items):
        btn = QPushButton(text)
        btn.setMinimumWidth(0)
        btn.clicked.connect(slot)
        grid.addWidget(btn, i // columns, i % columns)
    return holder


def _task_progress(task):
    """Adapt a core ``(percent, message)`` callback to a ``QgsTask``.

    ``QgsTask`` only exposes ``setProgress`` — progress *text* belongs to the
    task description, so messages are dropped rather than raising on a binding
    that does not exist in every QGIS build.
    """
    def _cb(pct, message=""):
        if task.isCanceled():
            raise RuntimeError("cancelled 已取消")
        task.setProgress(float(max(0, min(100.0, float(pct)))))
    return _cb


# ---------------------------------------------------------------------------
class Geo3LawDock(QgsDockWidget):
    TITLE = "Geo3Law — 地理学第三定律"

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle(self.TITLE)
        self.setObjectName("Geo3LawDock")
        self._task = None
        self._last = {}
        self._build_ui()

    # -- UI ---------------------------------------------------------------
    def _build_ui(self):
        self.setMinimumWidth(330)
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        head = QLabel("<b>Geo3Law</b> v%s<br/>"
                      "<span style='color:palette(mid)'>地理环境越相似，属性越相似 —— "
                      "把第三定律变成可复现的算子。</span>" % __version__)
        head.setWordWrap(True)
        outer.addWidget(head)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(qt_enum(Qt, "ScrollBarPolicy",
                                                    "ScrollBarAsNeeded", 0))
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(8)
        layout.addWidget(self._step_data())
        layout.addWidget(self._step_model())
        layout.addWidget(self._step_run())
        layout.addWidget(self._step_qc())
        layout.addWidget(self._step_repro())
        layout.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        outer.addWidget(self.progress)
        self.status = QLabel("就绪 (ready)")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.setWidget(root)

    def _group(self, title):
        """A form group that wraps its labels above the field when narrow.

        Without ``WrapLongRows`` a bilingual label column forces a ~630 px
        minimum width and the panel gets a horizontal scrollbar — measured, not
        guessed (see tests/ui_snapshot.py).
        """
        box = QGroupBox(title)
        form = QFormLayout()
        form.setLabelAlignment(qt_enum(Qt, "AlignmentFlag", "AlignLeft", 0x0001))
        form.setRowWrapPolicy(qt_enum(QFormLayout, "RowWrapPolicy", "WrapLongRows", 1))
        form.setFieldGrowthPolicy(
            qt_enum(QFormLayout, "FieldGrowthPolicy", "AllNonFixedFieldsGrow", 1))
        form.setContentsMargins(8, 6, 8, 6)
        box.setLayout(form)
        return box

    # ① data ---------------------------------------------------------------
    def _step_data(self):
        box = self._group("① 数据 (data)")
        form = box.layout()

        self.cov_list = QListWidget()
        self.cov_list.setMaximumHeight(96)
        form.addRow("协变量栅格 (covariates)", self.cov_list)

        form.addRow("", _button_grid([
            ("当前", self._add_current),
            ("全部", self._add_all_rasters),
            ("移除", self._remove_selected),
            ("清空", self._clear_covariates),
        ]))

        self.all_bands = QCheckBox("使用每个栅格的全部波段 (all bands)")
        self.all_bands.setChecked(True)
        form.addRow("", self.all_bands)

        self.sample_combo = QgsMapLayerComboBox()
        self.sample_combo.setFilters(self._vector_filter())
        self.sample_combo.layerChanged.connect(self._on_sample_layer)
        form.addRow("样点图层 (samples)", self.sample_combo)

        self.field_combo = QgsFieldComboBox()
        form.addRow("目标字段 (target)", self.field_combo)

        # QgsMapLayerComboBox auto-selects a newly added layer *without*
        # emitting layerChanged, so the field list must be synced explicitly.
        # The connection is kept so it can be dropped again: closing the panel
        # used to leave a lambda connected to the project singleton, which fires
        # against a deleted C++ object after the plugin is unloaded.
        self._project_conn = QgsProject.instance().layersAdded.connect(
            self._on_layers_added)
        self._on_sample_layer(self.sample_combo.currentLayer())

        self.target_combo = QComboBox()
        for key, text in LEX.TARGET_TYPES:
            self.target_combo.addItem(LEX.short_label(text), key)
            self.target_combo.setItemData(self.target_combo.count() - 1, text,
                                          qt_enum(Qt, "ItemDataRole", "ToolTipRole"))
        _compact(self.target_combo)
        form.addRow("目标类型 (target type)", self.target_combo)
        return box

    @staticmethod
    def _vector_filter():
        from qgis.core import QgsMapLayerProxyModel

        holder = getattr(QgsMapLayerProxyModel, "Filter", QgsMapLayerProxyModel)
        return getattr(holder, "PointLayer")

    def _on_layers_added(self, _layers=None):
        """Keep the field list in sync when a layer is added to the project."""
        try:
            self._on_sample_layer(self.sample_combo.currentLayer())
        except RuntimeError:          # dock already deleted
            pass

    def _disconnect_project(self):
        conn = getattr(self, "_project_conn", None)
        if conn is None:
            return
        try:
            QgsProject.instance().layersAdded.disconnect(conn)
        except (TypeError, RuntimeError):
            try:
                QgsProject.instance().layersAdded.disconnect(self._on_layers_added)
            except (TypeError, RuntimeError):
                pass
        self._project_conn = None

    def shutdown(self):
        """Called from ``plugin.unload`` before the widget is destroyed."""
        self._cancel()
        self._disconnect_project()

    def closeEvent(self, event):
        self._disconnect_project()
        super().closeEvent(event)

    def _on_sample_layer(self, layer):
        """``layerChanged`` hands back a ``QgsMapLayer`` pointer.

        PyQt does not downcast it to ``QgsVectorLayer``, and
        ``QgsFieldComboBox.setLayer`` only accepts the derived type — passing
        the base pointer raises and would leave the field list silently empty.
        """
        if layer is None:
            return
        vector = layer if isinstance(layer, QgsVectorLayer) \
            else QgsProject.instance().mapLayer(layer.id())
        if isinstance(vector, QgsVectorLayer):
            self.field_combo.setLayer(vector)
            current = self.field_combo.currentField()
            if current and current.strip().lower() in ("fid", "id", "ogc_fid", "objectid"):
                # The combo defaults to the first column; on a GeoPackage that
                # is the feature id, which is never the variable of interest.
                self._log("提示：目标字段当前是要素编号 '%s'。它通常不是目标变量，"
                          "请在①中选择真正的属性字段。" % current)
        else:
            self._log("该图层不是矢量图层 (not a vector layer)")

    def _add_current(self):
        layer = self.iface.activeLayer() if self.iface is not None else None
        if layer is not None and layer.type() == qt_enum(
                QgsMapLayer, "LayerType", "RasterLayer"):
            self._append_covariate(layer)

    def _add_all_rasters(self):
        for layer in QgsProject.instance().mapLayers().values():
            if layer.type() == qt_enum(QgsMapLayer, "LayerType", "RasterLayer"):
                self._append_covariate(layer)

    def _append_covariate(self, layer):
        for i in range(self.cov_list.count()):
            if self.cov_list.item(i).data(USER_ROLE) == layer.source():
                return
        item = QListWidgetItem("%s (%d 波段)" % (layer.name(), layer.bandCount()))
        item.setData(USER_ROLE, layer.source())
        item.setData(BAND_ROLE, int(layer.bandCount()))
        item.setToolTip(layer.source())
        self.cov_list.addItem(item)

    def _remove_selected(self):
        for item in self.cov_list.selectedItems():
            self.cov_list.takeItem(self.cov_list.row(item))

    def _clear_covariates(self):
        self.cov_list.clear()

    # ② model --------------------------------------------------------------
    def _step_model(self):
        box = self._group("② 相似度模型 (similarity model)")
        form = box.layout()
        self.family_combo = self._combo(LEX.FAMILIES, form, "相似度族 (family)")
        self.metric_combo = self._combo(LEX.METRICS, form, "距离度量 (metric)")
        self.kernel_combo = self._combo(LEX.KERNELS, form, "核/隶属函数 (kernel)")
        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 100000)
        self.k_spin.setValue(12)
        form.addRow("邻域 k (neighbours)", self.k_spin)
        self.bw_spin = QDoubleSpinBox()
        self.bw_spin.setRange(0.01, 100.0)
        self.bw_spin.setSingleStep(0.1)
        self.bw_spin.setValue(1.0)
        form.addRow("带宽系数 (bandwidth ×)", self.bw_spin)
        self.sharp_spin = QDoubleSpinBox()
        self.sharp_spin.setRange(0.0, 100.0)
        self.sharp_spin.setSingleStep(0.5)
        self.sharp_spin.setValue(1.0)
        form.addRow("尖锐度 p (sharpness)", self.sharp_spin)
        self.agg_combo = self._combo(LEX.AGGREGATES, form, "聚合方式 (aggregate)")
        self.weight_combo = self._combo(LEX.WEIGHT_MODES, form, "协变量权重 (weights)")
        hint = QLabel("<span style='color:palette(mid)'>不确定就先用默认值，"
                      "再到 ④ 跑一次敏感性分析。</span>")
        hint.setWordWrap(True)
        form.addRow("", hint)
        return box

    def _combo(self, table, form, label):
        combo = QComboBox()
        for key, text in table:
            combo.addItem(LEX.short_label(text), key)
            combo.setItemData(combo.count() - 1, text, qt_enum(Qt, "ItemDataRole", "ToolTipRole"))
        _compact(combo)
        form.addRow(label, combo)
        return combo

    # ③ run ----------------------------------------------------------------
    def _step_run(self):
        box = self._group("③ 运行 (run)")
        form = box.layout()
        row = QHBoxLayout()
        self.out_edit = QLineEdit(self._default_outdir())
        browse = QPushButton("…")
        browse.setMaximumWidth(32)
        browse.clicked.connect(self._browse_outdir)
        row.addWidget(self.out_edit, 1)
        row.addWidget(browse, 0)
        holder = QWidget()
        holder.setLayout(row)
        form.addRow("输出目录 (output)", holder)

        self.cv_btn = QPushButton("先做交叉验证 (LOO check)")
        self.cv_btn.clicked.connect(self.run_loo)
        form.addRow("", self.cv_btn)

        self.map_btn = QPushButton("生成预测图 (map prediction)")
        self.map_btn.clicked.connect(self.run_predict)
        form.addRow("", self.map_btn)

        self.cls_btn = QPushButton("生成分类图 (map classes)")
        self.cls_btn.clicked.connect(self.run_classify)
        form.addRow("", self.cls_btn)

        self.cancel_btn = QPushButton("取消 (cancel)")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        form.addRow("", self.cancel_btn)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(150)
        self.log_view.setMinimumWidth(120)
        self.log_view.setPlaceholderText("运行日志 (log)")
        form.addRow(self.log_view)
        return box

    def _default_outdir(self):
        home = QgsProject.instance().homePath()
        return home or tempfile.gettempdir()

    def _browse_outdir(self):
        path = QFileDialog.getExistingDirectory(self, "选择输出目录", self.out_edit.text())
        if path:
            self.out_edit.setText(path)

    # ④ QC ----------------------------------------------------------------
    def _step_qc(self):
        box = self._group("④ 质控 (quality control)")
        form = box.layout()
        self.extrap_spin = QDoubleSpinBox()
        self.extrap_spin.setRange(0.0, 1.0)
        self.extrap_spin.setSingleStep(0.05)
        self.extrap_spin.setValue(0.5)
        form.addRow("外推阈值 (extrap threshold)", self.extrap_spin)

        self.sens_btn = QPushButton("敏感性分析 (sensitivity grid)")
        self.sens_btn.clicked.connect(self.run_sensitivity)
        form.addRow("", self.sens_btn)

        self.rep_btn = QPushButton("代表性评分 (representativeness)")
        self.rep_btn.clicked.connect(self.run_represent)
        form.addRow("", self.rep_btn)

        self.selftest_btn = QPushButton("内置自检 (self-test)")
        self.selftest_btn.clicked.connect(self.run_selftest)
        form.addRow("", self.selftest_btn)
        return box

    # ⑤ reproducibility ---------------------------------------------------
    def _step_repro(self):
        box = self._group("⑤ 复现 (reproducibility)")
        form = box.layout()
        self.json_view = QPlainTextEdit()
        self.json_view.setReadOnly(True)
        self.json_view.setMaximumHeight(120)
        self.json_view.setPlainText(self._params_json())
        form.addRow(self.json_view)

        form.addRow("", _button_grid([
            ("刷新", lambda: self.json_view.setPlainText(self._params_json())),
            ("复制", self._copy_json),
            ("保存", self._save_json),
            ("载入", self._load_json),
        ]))

        self.open_alg_btn = QPushButton("打开对应的 Processing 算法…")
        self.open_alg_btn.clicked.connect(self._open_algorithm)
        form.addRow("", self.open_alg_btn)
        return box

    # -- parameter collection ---------------------------------------------
    def _sources(self):
        out = []
        use_all = self.all_bands.isChecked()
        for i in range(self.cov_list.count()):
            item = self.cov_list.item(i)
            path = item.data(USER_ROLE)
            band_count = int(item.data(BAND_ROLE) or 0)
            if band_count <= 0:
                try:
                    import re

                    m = re.search(r"\((\d+)\s*波段\)", item.text())
                    band_count = int(m.group(1)) if m else 1
                except Exception:
                    band_count = 1
            bands = range(1, band_count + 1) if use_all else [1]
            for b in bands:
                out.append((path, int(b)))
        return out

    def _spec(self):
        return SimilaritySpec(
            family=self.family_combo.currentData(),
            metric=self.metric_combo.currentData(),
            kernel=self.kernel_combo.currentData(),
            k=self.k_spin.value(),
            bandwidth_factor=self.bw_spin.value(),
            sharpness=self.sharp_spin.value(),
            aggregate=self.agg_combo.currentData(),
            weight_mode=self.weight_combo.currentData(),
        )

    def _params(self):
        return {
            "covariates": [{"path": p, "band": b} for p, b in self._sources()],
            "all_bands": bool(self.all_bands.isChecked()),
            "samples": self.sample_combo.currentLayer().name()
            if self.sample_combo.currentLayer() else None,
            "field": self.field_combo.currentField() or None,
            "target_type": self.target_combo.currentData(),
            "spec": {
                "family": self.family_combo.currentData(),
                "metric": self.metric_combo.currentData(),
                "kernel": self.kernel_combo.currentData(),
                "k": self.k_spin.value(),
                "bandwidth_factor": self.bw_spin.value(),
                "sharpness": self.sharp_spin.value(),
                "aggregate": self.agg_combo.currentData(),
                "weight_mode": self.weight_combo.currentData(),
            },
            "extrap_threshold": self.extrap_spin.value(),
            "output_dir": self.out_edit.text(),
        }

    def _params_json(self):
        try:
            return json.dumps(self._params(), ensure_ascii=False, indent=2)
        except Exception as exc:
            return "{}  # %s" % exc

    def _copy_json(self):
        QgsApplication.clipboard().setText(self.json_view.toPlainText())
        self._say("参数已复制到剪贴板 (copied)")

    def _save_json(self):
        path, _f = QFileDialog.getSaveFileName(self, "保存参数", "geo3law_params.json",
                                              "JSON (*.json)")
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._params(), fh, ensure_ascii=False, indent=2)
        self._say("参数已保存 (saved): %s" % path)

    def _load_json(self):
        path, _f = QFileDialog.getOpenFileName(self, "载入参数", "", "JSON (*.json)")
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            self._say("无法读取参数文件: %s" % exc, error=True)
            return
        spec = data.get("spec") or {}
        mapping = [("family", self.family_combo), ("metric", self.metric_combo),
                   ("kernel", self.kernel_combo), ("aggregate", self.agg_combo),
                   ("weight_mode", self.weight_combo)]
        for key, combo in mapping:
            if key in spec:
                idx = combo.findData(spec[key])
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        if "k" in spec:
            self.k_spin.setValue(int(spec["k"]))
        if "bandwidth_factor" in spec:
            self.bw_spin.setValue(float(spec["bandwidth_factor"]))
        if "sharpness" in spec:
            self.sharp_spin.setValue(float(spec["sharpness"]))
        if "target_type" in data:
            idx = self.target_combo.findData(data["target_type"])
            if idx >= 0:
                self.target_combo.setCurrentIndex(idx)
        if "extrap_threshold" in data:
            self.extrap_spin.setValue(float(data["extrap_threshold"]))
        if data.get("output_dir"):
            self.out_edit.setText(data["output_dir"])
        if "all_bands" in data:
            self.all_bands.setChecked(bool(data["all_bands"]))

        # One list item per raster file, carrying the *real* band count. The
        # parameter file stores one (path, band) entry per used band, so the old
        # loader created one item per band, each labelled "(1 波段)" — reloading
        # a 3-band scene then fed band 1 three times into the model.
        self.cov_list.clear()
        grouped = {}
        for cov in data.get("covariates") or []:
            cov_path = cov.get("path")
            if not cov_path:
                continue
            grouped.setdefault(cov_path, []).append(int(cov.get("band") or 1))
        for cov_path, bands in grouped.items():
            n_bands = max(bands)
            item = QListWidgetItem("%s (%d 波段)"
                                   % (os.path.basename(cov_path), n_bands))
            item.setData(USER_ROLE, cov_path)
            item.setData(BAND_ROLE, n_bands)
            item.setToolTip(cov_path)
            self.cov_list.addItem(item)

        # A parameter file is only reproducible if the *layers* come back too;
        # the JSON stores layer names, which nothing used to resolve.
        sample_name = data.get("samples")
        restored = False
        if sample_name:
            for lyr in QgsProject.instance().mapLayers().values():
                if isinstance(lyr, QgsVectorLayer) and lyr.name() == sample_name:
                    self.sample_combo.setLayer(lyr)
                    self._on_sample_layer(lyr)
                    restored = True
                    break
            if not restored:
                self._log("参数文件中的样点图层 '%s' 不在当前工程中，请手动选择。"
                          " (layer not in the project)" % sample_name)
        if restored and data.get("field"):
            self.field_combo.setField(str(data["field"]))
        self.json_view.setPlainText(self._params_json())
        self._say("参数已载入 (loaded)")
        # No automatic re-run: loading parameters must not silently start a job.

    # -- shared run plumbing ----------------------------------------------
    def _prepare(self, need_field=False):
        sources = self._sources()
        if not sources:
            raise ValueError("请先添加协变量栅格 (add covariates)")
        layer = self.sample_combo.currentLayer()
        if layer is None:
            raise ValueError("请选择样点图层 (choose a sample layer)")
        field = self.field_combo.currentField() or None
        if need_field and not field:
            raise ValueError("请选择目标字段 (choose a target field)")

        stack = RasterStack(sources)
        try:
            samples = qio.read_samples(layer, stack, field)
        finally:
            stack.close()
        if samples.n_valid < 3:
            raise ValueError("有效样点不足 3 个 (fewer than 3 usable samples)")

        target = "continuous"
        if field:
            detected, why = qio.detect_target_type(layer.fields(), field, samples.values)
            choice = self.target_combo.currentData()
            target = detected if choice == "auto" else choice
            if samples.class_labels is not None:
                target = "categorical"
            self._log("目标类型: %s (%s)" % (target, why))
        return sources, layer, field, samples, target

    def _run_task(self, description, payload, on_done):
        if self._task is not None:
            self._say("已有任务在运行 (busy)", error=True)
            return
        task = ComputeTask(description, payload)
        task.taskCompleted.connect(lambda: self._finish(task, on_done, True))
        task.taskTerminated.connect(lambda: self._finish(task, on_done, False))
        self._task = task
        self._set_busy(True, description)
        QgsApplication.taskManager().addTask(task)

    def _finish(self, task, on_done, ok):
        self._task = None
        self._set_busy(False)
        if not ok or task.error:
            self._log("失败 (failed): %s" % (task.error or "terminated"))
            self._say("运行失败，详见日志 (failed)", error=True)
            return
        try:
            on_done(task.result)
        except Exception as exc:
            self._log(traceback.format_exc())
            self._say("结果加载失败: %s" % exc, error=True)

    def _set_busy(self, busy, text=""):
        for btn in (self.cv_btn, self.map_btn, self.cls_btn, self.sens_btn,
                    self.rep_btn, self.selftest_btn):
            btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)
            self._say(text or "运行中…")

    def _cancel(self):
        if self._task is not None:
            self._task.cancel()
            self._say("正在取消 (cancelling)…")

    # -- logging ----------------------------------------------------------
    def _log(self, message):
        self.log_view.appendPlainText(str(message))
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _say(self, message, error=False):
        self.status.setText(message)
        if error and self.iface is not None:
            try:
                self.iface.messageBar().pushWarning("Geo3Law", message)
            except (AttributeError, RuntimeError, TypeError) as exc:
                log_warning("Could not show a Geo3Law warning in the message bar: %s" % exc)

    # -- operations -------------------------------------------------------
    def run_loo(self):
        try:
            sources, layer, field, samples, target = self._prepare(need_field=True)
            spec = self._spec()
        except Exception as exc:
            return self._say(str(exc), error=True)

        def payload(task):
            metrics, pred, unc, smax = loo_cv(spec, samples.X, samples.values, target,
                                              labels=samples.class_labels)
            return {"metrics": metrics, "pred": pred, "smax": smax, "target": target,
                    "samples": samples, "layer": layer, "field": field, "spec": spec}

        def done(res):
            m = res["metrics"]
            if res["target"] == "categorical":
                self._log("LOO: n=%d  OA=%.4f  κ=%.4f  k=%d"
                          % (m.get("n", 0), m.get("oa", float("nan")),
                             m.get("kappa", float("nan")), m.get("k_used", 0)))
            else:
                self._log("LOO: n=%d  R²=%.4f  RMSE=%.4f  MAE=%.4f  k=%d"
                          % (m.get("n", 0), m.get("r2", float("nan")),
                             m.get("rmse", float("nan")), m.get("mae", float("nan")),
                             m.get("k_used", 0)))
            self._say("交叉验证完成 (LOO done)")
            self._last["loo"] = m
            self.json_view.setPlainText(self._params_json())

        self._run_task("Geo3Law · 交叉验证", payload, done)

    def _map(self, categorical):
        try:
            sources, layer, field, samples, target = self._prepare(need_field=True)
            spec = self._spec()
        except Exception as exc:
            return self._say(str(exc), error=True)
        if categorical and target != "categorical":
            return self._say("目标字段不是类别型 (target is not categorical)", error=True)

        outdir = self.out_edit.text() or self._default_outdir()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(outdir, "geo3law_%s_%s.tif"
                           % ("class" if categorical else "pred", stamp))
        threshold = self.extrap_spin.value()
        model_target = "categorical" if categorical else target

        def payload(task):
            stack = RasterStack(sources)
            try:
                model = ThirdLawModel(spec, samples.X, samples.values,
                                      target_type=model_target,
                                      extrap_threshold=threshold)
                stats = predict_raster(model, stack, out, nodata=-9999.0,
                                       max_cells=2_000_000,
                                       progress=_task_progress(task),
                                       should_stop=task.isCanceled)
                return {"model": model, "stats": stats, "path": out, "samples": samples,
                        "target": model_target, "layer": layer, "field": field}
            finally:
                stack.close()

        def done(res):
            stats = res["stats"]
            self._log("输出 (output): %s" % res["path"])
            self._log("有效像元 %d，外推占比 %.2f%%"
                      % (stats.get("n_valid_pixels", 0), 100 * stats.get("extrap_share", 0)))
            q = stats.get("sim_max_quantiles") or {}
            if q:
                self._log("sim_max: p05=%.3f p50=%.3f p95=%.3f"
                          % (q["p05"], q["p50"], q["p95"]))

            record = META.build_record(
                "geo3law_classify" if categorical else "geo3law_predict",
                model_info=res["model"].info(),
                extra={"source": "dock panel", "params": self._params(),
                       "stats": {k: v for k, v in stats.items() if k != "output"},
                       "class_labels": res["samples"].class_labels},
                version=__version__,
            )
            META.write_sidecar(res["path"], record)
            META.embed_file_metadata(res["path"], record)

            rlayer = QgsRasterLayer(res["path"], os.path.basename(res["path"]))
            if not rlayer.isValid():
                return self._say("栅格加载失败 (invalid raster)", error=True)
            META.annotate_layer(rlayer, record, title="Geo3Law · %s" % rlayer.name())
            QgsProject.instance().addMapLayer(rlayer)
            if categorical:
                self._style_classes(rlayer, res["samples"].class_labels,
                                    res["model"].class_values_)
            self._say("已生成 %s (map created)" % os.path.basename(res["path"]))
            self._last["map"] = res["path"]

        self._run_task("Geo3Law · %s" % ("分类" if categorical else "预测"), payload, done)

    def run_predict(self):
        self._map(False)

    def run_classify(self):
        self._map(True)

    def _style_classes(self, layer, labels, values):
        try:
            from qgis.core import QgsPalettedRasterRenderer
            from qgis.PyQt.QtGui import QColor

            classes = []
            n = max(len(values), 1)
            for i, value in enumerate(values):
                label = str(labels[i]) if labels and i < len(labels) else str(value)
                classes.append(QgsPalettedRasterRenderer.Class(
                    float(value), QColor.fromHsvF((i / n) % 1.0, 0.62, 0.92), label))
            layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 3, classes))
            layer.triggerRepaint()
        except Exception as exc:
            self._say("分类图层样式设置失败: %s" % exc, error=True)

    def run_sensitivity(self):
        try:
            sources, layer, field, samples, target = self._prepare(need_field=True)
            spec = self._spec()
        except Exception as exc:
            return self._say(str(exc), error=True)

        base = spec.describe()
        base["bandwidth"] = None
        base.pop("bandwidth_effective", None)
        base.pop("n_samples", None)
        base.pop("n_covariates", None)
        base.pop("weights", None)

        def payload(task):
            return sensitivity_grid(base, samples.X, samples.values, target,
                                    kernels=["gaussian", "exponential", "inverse",
                                             "linear", "trapezoid"],
                                    metrics=["euclidean", "manhattan", "mahalanobis"],
                                    ks=[4, 8, 12, 16, 24],
                                    bandwidth_factors=[0.5, 1.0, 2.0],
                                    families=[base.get("family", "kernel")],
                                    progress=_task_progress(task),
                                    should_stop=task.isCanceled)

        def done(rows):
            key = "oa" if target == "categorical" else "r2"
            self._log("敏感性分析: %d 个组合，按 %s 排序" % (len(rows), key))
            for row in rows[:6]:
                self._log("  %-11s %-11s %-11s k=%2d bw=%.1f → %.4f"
                          % (row.get("metric"), row.get("kernel"), row.get("aggregate"),
                             int(row.get("k", 0)), float(row.get("bandwidth_factor", 1)),
                             float(row.get(key) or float("nan"))))
            values = [r.get(key) for r in rows if r.get(key) is not None]
            if values:
                spread = max(values) - min(values)
                self._log("%s 区间 %.4f–%.4f（跨度 %.4f）"
                          % (key, min(values), max(values), spread))
                if spread > 0.1:
                    self._log("⚠ 结果对该选择高度敏感，论文中应报告区间而非单值。")
            self._say("敏感性分析完成 (sensitivity done)")
            self._last["sensitivity"] = rows

        self._run_task("Geo3Law · 敏感性分析", payload, done)

    def run_represent(self):
        try:
            sources, layer, field, samples, target = self._prepare(need_field=False)
            spec = self._spec()
        except Exception as exc:
            return self._say(str(exc), error=True)

        outdir = self.out_edit.text() or self._default_outdir()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(outdir, "geo3law_rep_%s.gpkg" % stamp)

        def payload(task):
            stack = RasterStack(sources)
            try:
                model = ThirdLawModel(spec, samples.X, None)
                counts, n_pixels = representativeness(
                    model, stack, progress=_task_progress(task),
                    should_stop=task.isCanceled)
            finally:
                stack.close()
            diag = sample_diagnostics(spec, samples.X)
            return {"counts": counts, "pixels": n_pixels, "diag": diag, "path": out}

        def done(res):
            self._write_representative_layer(res, layer, samples, spec)

        self._run_task("Geo3Law · 代表性评分", payload, done)

    def _write_representative_layer(self, res, layer, samples, spec):
        """Build the scored point layer (source attributes + six new fields).

        Scoring is aligned by feature id, never by row order: re-reading a
        provider is allowed to return a different order, ids are not.
        """
        counts = res["counts"]
        n_pixels = max(int(res["pixels"]), 1)
        rep = counts / float(n_pixels)
        diag = res["diag"]

        score = {}
        for i, fid in enumerate(samples.feat_ids):
            score[int(fid)] = [float(rep[i]), int(counts[i]), float(diag["nn_sim"][i]),
                               float(diag["crowd"][i]), float(diag["mean_sim"][i]),
                               1 if diag["nn_sim"][i] < 0.3 else 0]

        fields = QgsFields(layer.fields())
        for name, kind in (("rep_score", "double"), ("used_pixels", "long"),
                           ("nn_sim", "double"), ("crowd", "double"),
                           ("mean_sim", "double"), ("rare", "int")):
            fields.append(QgsField(name, field_type(kind)))

        # Match the source geometry: 0.1.2 always built a *Point* memory layer,
        # so scoring a polygon sample layer (centroid sampling is supported)
        # silently turned every feature into a point.
        try:
            from qgis.core import QgsWkbTypes

            geom_name = QgsWkbTypes.displayString(QgsWkbTypes.flatType(layer.wkbType()))
        except Exception:
            geom_name = None
        mem = QgsVectorLayer(geom_name or "Point", "Geo3Law 代表性评分", "memory")
        mem.setCrs(layer.crs())
        provider = mem.dataProvider()
        provider.addAttributes(list(fields))
        mem.updateFields()

        feats = []
        for feat in layer.getFeatures():
            out = QgsFeature(mem.fields())
            out.setGeometry(feat.geometry())
            extra = score.get(int(feat.id()))
            out.setAttributes(list(feat.attributes()) + (extra if extra else [None] * 6))
            feats.append(out)
        provider.addFeatures(feats)
        mem.updateExtents()

        target = res["path"]
        written = False
        try:
            result = QgsVectorFileWriter.writeAsVectorFormat(
                mem, target, "UTF-8", mem.crs(), "GPKG")
            err = result[0] if isinstance(result, tuple) else result
            written = (err == qt_enum(QgsVectorFileWriter, "WriterError", "NoError"))
            if not written:
                self._log("写入 GPKG 失败 (code %s)，改用内存图层" % err)
        except Exception:
            self._log(traceback.format_exc())

        if written:
            result_layer = QgsVectorLayer(target, os.path.basename(target), "ogr")
        else:
            result_layer = mem
        if not result_layer.isValid():
            return self._say("无法创建输出图层", error=True)

        unused = int((counts == 0).sum())
        self._log("Σrep_score=%.2f（应等于 k=%d）  未使用样点 %d/%d"
                  % (float(rep.sum()), spec.k, unused, counts.size))
        if unused:
            self._log("%d 个样点从未进入任何像元的邻域，可考虑剔除 (redundant)." % unused)

        record = META.build_record("geo3law_represent", model_info=spec.describe(),
                                   extra={"source": "dock panel", "never_used": unused,
                                          "pixels": n_pixels}, version=__version__)
        if written:
            META.write_sidecar(target, record)
            META.embed_file_metadata(target, record)
        META.annotate_layer(result_layer, record, title="Geo3Law · 代表性评分")
        QgsProject.instance().addMapLayer(result_layer)
        self._say("代表性评分完成 (representativeness done)")

    def run_selftest(self):
        def payload(task):
            return run_selftests(progress=_task_progress(task),
                                 should_stop=task.isCanceled)

        def done(results):
            s = selftest_summary(results)
            for r in results:
                self._log("[%s] %s — %s" % ("PASS" if r["passed"] else "FAIL",
                                            r["name"], r["detail"]))
            self._log("自检: %d/%d 通过" % (s["passed"], s["total"]))
            self._say("自检 %d/%d" % (s["passed"], s["total"]),
                      error=not s["ok"])

        self._run_task("Geo3Law · 内置自检", payload, done)

    # -- hand-off to Processing -------------------------------------------
    def _open_algorithm(self):
        alg_id = "geo3law:geo3law_classify" if self.target_combo.currentData() == "categorical" \
            else "geo3law:geo3law_predict"
        try:
            import processing

            processing.execAlgorithmDialog(alg_id, {})
        except Exception as exc:
            self._say("无法打开算法对话框: %s (open it from the toolbox)" % exc, error=True)


__all__ = ["Geo3LawDock", "ComputeTask"]
