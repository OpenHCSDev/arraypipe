"""Domain-neutral UI bridge identities shared by arraypipe authoring editors."""

from __future__ import annotations

from formbridge.bridge.identities import (
    UiBridgeIdentity,
    UiStableWidgetIdentity,
    UiStableWindowIdentity,
    UiStateSurfaceIdentityBase,
)

from arraypipe.application import Application


class PipelineDebugToolbarWidgetIdentity(UiBridgeIdentity):
    value = "pipeline_debug_toolbar"


class KnowledgeBaseWindowIdentity(UiStableWindowIdentity):
    value = "knowledge_base"
    title = "Knowledge Base"


class PipelineDebugSessionStateSurfaceIdentity(
    UiStateSurfaceIdentityBase
):
    value = "pipeline_debug_toolbar.session"


class DatasetListWidgetIdentity(UiStableWidgetIdentity):
    value = "datasets"
    title = "Datasets"


class SystemMonitorWindowIdentity(UiStableWindowIdentity):
    value = "system_monitor"
    title = "System Monitor"


class ZmqServerManagerWindowIdentity(UiStableWindowIdentity):
    value = "zmq_server_manager"
    title = "ZMQ Server Manager"


class LogViewerWindowIdentity(UiStableWindowIdentity):
    value = "log_viewer"
    title = "Log Viewer"


class DatasetBrowserWindowIdentity(UiStableWindowIdentity):
    value = "dataset_browser"
    title = "Dataset Browser"


class DatasetListCodeDocumentIdentity(UiBridgeIdentity):
    value = "datasets.orchestrator_config"
    widget_identity = DatasetListWidgetIdentity


class DatasetListStateSurfaceIdentity(
    UiStateSurfaceIdentityBase
):
    value = "datasets.state"


class DatasetLiveMeasurementsStateSurfaceIdentity(
    UiStateSurfaceIdentityBase
):
    value = "datasets.live_measurements"


class PipelineEditorStateSurfaceIdentity(
    UiStateSurfaceIdentityBase
):
    value = "pipeline_editor.state"


class PipelineEditorWidgetIdentity(UiStableWidgetIdentity):
    value = "pipeline_editor"
    title = "Pipeline Editor"


class MainWindowWidgetIdentity(UiStableWidgetIdentity):
    """Stable identity for the active ArrayPipe application's main window."""

    value = "main_window"

    @classmethod
    def has_title(cls) -> bool:
        return True

    @classmethod
    def require_title(cls) -> str:
        return Application.active().display_name


class GlobalConfigWindowIdentity(UiStableWindowIdentity):
    """Stable identity for the active ArrayPipe application's global config window."""

    value = "global_config"
    manager_scope_alias = ""

    @classmethod
    def has_title(cls) -> bool:
        return True

    @classmethod
    def require_title(cls) -> str:
        return f"Configure {Application.active().display_name}"


class AboutApplicationWindowIdentity(UiStableWindowIdentity):
    """Stable identity for the active ArrayPipe application's About window."""

    value = "about_application"

    @classmethod
    def has_title(cls) -> bool:
        return True

    @classmethod
    def require_title(cls) -> str:
        return f"About {Application.active().display_name}"
