"""Domain-neutral UI bridge identities shared by arraypipe authoring editors."""

from __future__ import annotations

from formbridge.bridge.identities import (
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


class PipelineEditorWidgetIdentity(UiStableWidgetIdentityDeclaration):
    value = "pipeline_editor"
    title = "Pipeline Editor"
