"""Domain-neutral UI bridge identities shared by arraypipe authoring editors."""

from __future__ import annotations

from formbridge.bridge.identities import UiStableWidgetIdentityDeclaration


class DatasetListWidgetIdentity(UiStableWidgetIdentityDeclaration):
    value = "datasets"
    title = "Datasets"


class PipelineEditorWidgetIdentity(UiStableWidgetIdentityDeclaration):
    value = "pipeline_editor"
    title = "Pipeline Editor"
