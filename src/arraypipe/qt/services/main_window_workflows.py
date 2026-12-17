"""Domainless workflow objects owned by an ArrayPipe PyQt main window."""

from __future__ import annotations

from dataclasses import dataclass

from formbridge.bridge.identities import UiStableWindowIdentityDeclaration
from pyqt_reactive.widgets.shared.dock_layout import DockPanes
from PySide6.QtWidgets import QWidget

from arraypipe.authoring.ui_identities import (
    DatasetListWidgetIdentity,
    PipelineEditorWidgetIdentity,
    SystemMonitorWindowIdentity,
    ZmqServerManagerWindowIdentity,
)
from arraypipe.qt.services.window_config import (
    WindowClassInitializeOnStartupMixin,
    WindowSpec,
)


@dataclass(frozen=True, kw_only=True)
class MainWindowSpecDefinition(WindowClassInitializeOnStartupMixin):
    """Declarative record for one WindowManager-managed window."""

    identity: type[UiStableWindowIdentityDeclaration]

    def build(self) -> WindowSpec:
        return WindowSpec(
            window_id=self.identity.require_value(),
            title=self.identity.require_title(),
            window_class=self.window_class,
            initialize_on_startup=self.initialize_on_startup,
            startup_presentation=self.startup_presentation,
        )


class MainWindowEmbeddedWidgets(DockPanes):
    """An ArrayPipe main window's embedded panes, addressed by their window ids."""

    __slots__ = ()

    def require_dataset_manager(self) -> QWidget:
        return self.require_pane(DatasetListWidgetIdentity.require_value()).widget

    def require_pipeline_editor(self) -> QWidget:
        return self.require_pane(PipelineEditorWidgetIdentity.require_value()).widget

    def require_zmq_manager(self) -> QWidget:
        return self.require_pane(ZmqServerManagerWindowIdentity.require_value()).widget

    def require_system_monitor(self) -> QWidget:
        return self.require_pane(SystemMonitorWindowIdentity.require_value()).widget

    def show_dataset_manager(self) -> None:
        self.require_pane(DatasetListWidgetIdentity.require_value()).show()

    def show_pipeline_editor(self) -> None:
        self.require_pane(PipelineEditorWidgetIdentity.require_value()).show()

    def show_zmq_manager(self) -> None:
        self.require_pane(ZmqServerManagerWindowIdentity.require_value()).show()

    def show_system_monitor(self) -> None:
        self.require_pane(SystemMonitorWindowIdentity.require_value()).show()
