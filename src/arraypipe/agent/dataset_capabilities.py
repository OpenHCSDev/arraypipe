"""Generic dataset-path capability declarations for the ArrayPipe agent surface."""

from __future__ import annotations

from arraypipe.agent.capability_declarations import (
    AgentCapabilityDeclaration,
    AgentFromFieldsServiceInvocation,
    MainThreadProgressCapability,
    ProgressAcknowledgedCapability,
)
from arraypipe.agent.capability_exposition import (
    AgentCapabilityExposition,
    CapabilityTargetContext,
    CapabilityVisibility,
    CapabilityWorkflowGroup,
    CapabilityWorkflowStage,
)
from arraypipe.agent.capability_transport import ToolName
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRequest,
    DatasetFileQueryResult,
    DatasetFileStreamRequest,
    DatasetFileStreamResult,
    DatasetImageSampleRequest,
    DatasetImageSampleResult,
    DatasetPathInspectionRequest,
    DatasetPathInspectionResult,
)
from arraypipe.agent.ui_connection import AgentConnectionRequestServiceInvocation


class DatasetPathCapability(AgentCapabilityDeclaration):
    """Capability that works from an explicit local dataset path."""

    exposition = AgentCapabilityExposition(
        workflow_group=CapabilityWorkflowGroup.DATASET_DATA,
        workflow_stage=CapabilityWorkflowStage.DATA_PREPARATION,
        target_context=CapabilityTargetContext.DATASET_PATH,
        visibility=CapabilityVisibility.BEGINNER,
    )


class InspectDatasetPathCapability(ProgressAcknowledgedCapability, DatasetPathCapability):
    wire_name = ToolName("inspect_dataset_path")
    cli_command = "inspect-dataset"
    title = "Inspect dataset path"
    description = (
        "Diagnostic-only, read-only inspection of a local dataset folder: source "
        "handler detection, dataset metadata, image-file samples, filename parse "
        "coverage, registry-derived format-specific candidate evidence, "
        "workspace-preparation advice, and structured workflow routing. "
        "It does not configure a running UI or make a handler override the setup "
        "route; use the dataset-manager code document plus selected-dataset init "
        "when the result must remain visible in the desktop. Dataset contents "
        "remain read-only."
    )
    service = "dataset_inspection"
    mutating = True
    side_effects = (
        "may_prepare_source_reader_runtime",
        "may_write_runtime_bundle_cache",
    )
    data_exposure = (
        "local_dataset_path",
        "dataset_metadata",
        "image_file_names",
        "result_artifact_names",
        "filename_parse_summaries",
    )
    security_requirements = ("AgentPathPolicy readable root",)
    input_contract = DatasetPathInspectionRequest
    output_contract = DatasetPathInspectionResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.dataset_inspection_service,
        method=lambda service, request: service.inspect(request),
    )


class QueryDatasetFilesCapability(MainThreadProgressCapability, DatasetPathCapability):
    wire_name = ToolName("query_dataset_files")
    cli_command = "query-dataset-files"
    title = "Query dataset files"
    description = (
        "Read-only query of image/result file records exposed "
        "by a local dataset inventory. Returns virtual image names, source "
        "paths, result artifact paths, and metadata from the same inventory "
        "API used by the Dataset Browser. For retained outputs outside the standard "
        "dataset layout, pass result_directory with kind='result'. This inspects "
        "persisted files and bounded native previews without handler detection "
        "or inferred acquisition identity; it does not attest writer success."
    )
    service = "dataset_inspection"
    data_exposure = (
        "local_dataset_path",
        "dataset_virtual_image_path",
        "dataset_source_image_path",
        "result_artifact_names",
        "file_metadata",
    )
    security_requirements = ("AgentPathPolicy readable root",)
    input_contract = DatasetFileQueryRequest
    output_contract = DatasetFileQueryResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.dataset_inspection_service,
        method=lambda service, request: service.query_files(request),
    )


class SampleDatasetImageCapability(MainThreadProgressCapability, DatasetPathCapability):
    wire_name = ToolName("sample_dataset_image")
    cli_command = "sample-dataset-image"
    title = "Sample dataset image"
    description = (
        "Resolves a dataset image by virtual/source path, full virtual path, "
        "or unique basename, then reads bounded pixels from a native-resolution "
        "region and returns its statistics scope, source/resolution shapes, selected "
        "resolution, and downsampling provenance. Omit resolution_index for safe "
        "automatic selection or pass 0 for exact full-resolution pixels."
    )
    service = "dataset_inspection"
    data_exposure = (
        "local_dataset_path",
        "dataset_virtual_image_path",
        "dataset_source_image_path",
        "bounded_image_pixels",
    )
    security_requirements = ("AgentPathPolicy readable root",)
    input_contract = DatasetImageSampleRequest
    output_contract = DatasetImageSampleResult
    invocation = AgentFromFieldsServiceInvocation(
        service=lambda context: context.dataset_inspection_service,
        method=lambda service, request: service.sample_image(request),
    )


class StreamDatasetFilesToViewerCapability(
    MainThreadProgressCapability, DatasetPathCapability
):
    wire_name = ToolName("stream_dataset_files_to_viewer")
    cli_command = "stream-dataset-files"
    title = "Stream dataset files to viewer"
    description = (
        "Resolves image or ROI result records by virtual path, source path, "
        "result path, basename, or bounded inventory query, then streams them "
        "to a managed viewer through the same core service used by the Dataset Browser. "
        "Set result_directory to reopen retained native results independently of "
        "their output location; dataset_path supplies the original source context. "
        "ROI reopening requires persisted source metadata, not filename guesses."
    )
    service = "dataset_streaming"
    mutating = True
    side_effects = ("launches_or_updates_managed_viewer",)
    data_exposure = (
        "local_dataset_path",
        "dataset_virtual_image_path",
        "dataset_source_image_path",
        "result_artifact_names",
        "viewer_connection",
    )
    runtime_requirements = ("streaming_viewer_runtime",)
    required_extras = ("viz",)
    security_requirements = ("AgentPathPolicy readable root",)
    input_contract = DatasetFileStreamRequest
    output_contract = DatasetFileStreamResult
    invocation = AgentConnectionRequestServiceInvocation(
        service=lambda context: context.dataset_streaming_service,
        method=lambda service, request, connection: service.stream_files(
            request, ui_bridge_connection=connection
        ),
    )
