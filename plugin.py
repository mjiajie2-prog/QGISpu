# -*- coding: utf-8 -*-
"""Plugin lifecycle: menu, toolbar, Dock panel, Processing provider.

Two entry points matter for the "dual form" requirement:

* :meth:`Geo3LawPlugin.initGui` — builds the GUI *and* registers the provider,
  so dragging the zip into QGIS immediately gives both halves;
* :meth:`Geo3LawPlugin.initProcessing` — the hook Processing calls when
  ``hasProcessingProvider=yes``; guarded so a double call is harmless.

``iface`` may be ``None`` (``qgis_process``), in which case only the provider is
registered — that is what makes ``qgis_process run geo3law:geo3law_predict``
work in a headless CI job.
"""

from __future__ import annotations

import os

from qgis.core import QgsApplication
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QToolBar

from .compat import QAction, log_warning, qt_enum, resource_path
from .provider import Geo3LawProvider

MENU_NAME = "&Geo3Law"
#: Online fallback when the package carries no offline ``docs/index.html``.
#: Points at the plugin's own page on the repository, which stays reachable
#: as long as the plugin is published (a project site can rot, this cannot).
DOCS_URL = "https://plugins.qgis.org/plugins/geo3law/"


class Geo3LawPlugin(object):
    def __init__(self, iface):
        self.iface = iface
        self.provider = None
        self.dock = None
        self.actions = []
        self.toolbar = None

    # -- lifecycle --------------------------------------------------------
    def initGui(self):
        self.initProcessing()
        if self.iface is None:          # headless: provider only
            return
        self._build_actions()

    def initProcessing(self):
        """Register the Processing provider (idempotent)."""
        if self.provider is not None:
            return
        registry = QgsApplication.processingRegistry()
        if registry is None:
            return
        try:
            self.provider = Geo3LawProvider()
            registry.addProvider(self.provider)
        except Exception as exc:
            self.provider = None
            log_warning("Could not register the Geo3Law Processing provider: %s" % exc)

    def unload(self):
        if self.iface is not None:
            for action in self.actions:
                try:
                    self.iface.removePluginMenu(MENU_NAME, action)
                    self.iface.removeToolBarIcon(action)
                except Exception as exc:
                    log_warning("Could not remove Geo3Law menu action: %s" % exc)
            self.actions = []
            if self.toolbar is not None:
                try:
                    self.iface.mainWindow().removeToolBar(self.toolbar)
                    self.toolbar.deleteLater()
                except Exception as exc:
                    log_warning("Could not remove Geo3Law toolbar: %s" % exc)
                self.toolbar = None
            if self.dock is not None:
                try:
                    if hasattr(self.dock, "shutdown"):
                        self.dock.shutdown()    # drops the project signal
                    self.iface.removeDockWidget(self.dock)
                    self.dock.deleteLater()
                except Exception as exc:
                    log_warning("Could not remove Geo3Law dock widget: %s" % exc)
                self.dock = None
        if self.provider is not None:
            try:
                QgsApplication.processingRegistry().removeProvider(self.provider)
            except Exception as exc:
                log_warning("Could not unregister the Geo3Law Processing provider: %s" % exc)
            self.provider = None

    # -- UI ---------------------------------------------------------------
    def _build_actions(self):
        icon = QIcon(resource_path("icon.svg"))
        main = self.iface.mainWindow()

        self.action = QAction(icon, "Geo3Law 面板 (panel)", main)
        self.action.setObjectName("geo3lawPanelAction")
        self.action.triggered.connect(self.show_dock)
        self.iface.addPluginToMenu(MENU_NAME, self.action)
        self.iface.addToolBarIcon(self.action)
        self.actions.append(self.action)

        self.toolbar = QToolBar("Geo3Law")
        self.toolbar.setObjectName("geo3lawToolbar")
        self.toolbar.addAction(self.action)

        self.selftest_action = QAction("运行自检 (self-test)", main)
        self.selftest_action.triggered.connect(self._show_selftest)
        self.iface.addPluginToMenu(MENU_NAME, self.selftest_action)
        self.actions.append(self.selftest_action)

        self.docs_action = QAction("打开文档 (documentation)", main)
        self.docs_action.triggered.connect(self._open_docs)
        self.iface.addPluginToMenu(MENU_NAME, self.docs_action)
        self.actions.append(self.docs_action)

        self.algorithms_action = QAction("算法列表 (algorithms in toolbox)", main)
        self.algorithms_action.triggered.connect(self._open_toolbox)
        self.iface.addPluginToMenu(MENU_NAME, self.algorithms_action)
        self.actions.append(self.algorithms_action)

    def show_dock(self):
        if self.iface is None:
            return
        if self.dock is None:
            from .gui.dock import Geo3LawDock

            self.dock = Geo3LawDock(self.iface, self.iface.mainWindow())
            area = qt_enum(Qt, "DockWidgetArea", "RightDockWidgetArea", 2)
            self.iface.addDockWidget(area, self.dock)
        self.dock.show()
        self.dock.raise_()

    # -- small actions ----------------------------------------------------
    def _show_selftest(self):
        self.show_dock()
        if self.dock is not None:
            self.dock.run_selftest()

    def _open_docs(self):
        from qgis.core import QDesktopServices
        from qgis.PyQt.QtCore import QUrl

        local = os.path.join(os.path.dirname(resource_path("icon.svg")), os.pardir, "docs", "index.html")
        target = QUrl.fromLocalFile(os.path.abspath(local)) if os.path.exists(local) else QUrl(DOCS_URL)
        QDesktopServices.openUrl(target)

    def _open_toolbox(self):
        try:
            import processing

            processing.execAlgorithmDialog("geo3law:geo3law_predict", {})
        except Exception as exc:
            log_warning("Could not open the Geo3Law algorithm dialog: %s" % exc)
            try:
                self.iface.showOptionsDialog()  # last resort: no silent failure
            except Exception as fallback_exc:
                log_warning("Could not open QGIS options as a fallback: %s" % fallback_exc)


__all__ = ["Geo3LawPlugin", "MENU_NAME"]
