"""Domain-neutral UI bridge identities shared by arraypipe authoring editors."""

from __future__ import annotations

from formbridge.bridge.identities import (
    UiCodeDocumentIdentityDeclaration,
    UiStableWidgetIdentityDeclaration,
    UiStableWindowIdentityDeclaration,
    UiStateSurfaceIdentityDeclarationBase,
    UiWidgetIdentityDeclaration,
)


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
