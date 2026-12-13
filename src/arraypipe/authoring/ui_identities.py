"""Domain-neutral UI bridge identities shared by arraypipe authoring editors."""

from __future__ import annotations

from formbridge.bridge.identities import (
    UiCodeDocumentIdentityDeclaration,
    UiStableWidgetIdentityDeclaration,
    UiStableWindowIdentityDeclaration,
    UiStateSurfaceIdentityDeclarationBase,
    UiWidgetIdentityDeclaration,
)

from arraypipe.application import Application


class PipelineDebugToolbarWidgetIdentity(UiWidgetIdentityDeclaration):
    value = "pipeline_debug_toolbar"


class KnowledgeBaseWindowIdentity(UiStableWindowIdentityDeclaration):
    value = "knowledge_base"
    title = "Knowledge Base"


class PipelineDebugSessionStateSurfaceIdentityDeclaration(
    UiStateSurfaceIdentityDeclarationBase
):
    value = "pipeline_debug_toolbar.session"


class DatasetListWidgetIdentity(UiStableWidgetIdentityDeclaration):
    value = "datasets"
    title = "Datasets"


class SystemMonitorWindowIdentity(UiStableWindowIdentityDeclaration):
    value = "system_monitor"
    title = "System Monitor"


class ZmqServerManagerWindowIdentity(UiStableWindowIdentityDeclaration):
    value = "zmq_server_manager"
    title = "ZMQ Server Manager"


class LogViewerWindowIdentity(UiStableWindowIdentityDeclaration):
    value = "log_viewer"
    title = "Log Viewer"


class DatasetBrowserWindowIdentity(UiStableWindowIdentityDeclaration):
    value = "dataset_browser"
    title = "Dataset Browser"


class DatasetListCodeDocumentIdentity(UiCodeDocumentIdentityDeclaration):
    value = "datasets.orchestrator_config"
    widget_identity = DatasetListWidgetIdentity


class DatasetListStateSurfaceIdentity(
    UiStateSurfaceIdentityDeclarationBase
):
    value = "datasets.state"


class DatasetLiveMeasurementsStateSurfaceIdentity(
    UiStateSurfaceIdentityDeclarationBase
):
    value = "datasets.live_measurements"


class PipelineEditorStateSurfaceIdentityDeclaration(
    UiStateSurfaceIdentityDeclarationBase
):
    value = "pipeline_editor.state"


class PipelineEditorWidgetIdentity(UiStableWidgetIdentityDeclaration):
    value = "pipeline_editor"
    title = "Pipeline Editor"


class MainWindowWidgetIdentity(UiStableWidgetIdentityDeclaration):
    """Stable identity for the active ArrayPipe application's main window."""

    value = "main_window"

    @classmethod
    def has_title(cls) -> bool:
        return True

    @classmethod
    def require_title(cls) -> str:
        return Application.active().display_name


class GlobalConfigWindowIdentity(UiStableWindowIdentityDeclaration):
    """Stable identity for the active ArrayPipe application's global config window."""

    value = "global_config"
    manager_scope_alias = ""

    @classmethod
    def has_title(cls) -> bool:
        return True

    @classmethod
    def require_title(cls) -> str:
        return f"Configure {Application.active().display_name}"


class AboutApplicationWindowIdentity(UiStableWindowIdentityDeclaration):
    """Stable identity for the active ArrayPipe application's About window."""

    value = "about_application"

    @classmethod
    def has_title(cls) -> bool:
        return True

    @classmethod
    def require_title(cls) -> str:
        return f"About {Application.active().display_name}"
