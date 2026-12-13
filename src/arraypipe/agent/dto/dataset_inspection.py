"""Dataset inspection DTOs for the headless ArrayPipe agent API."""

from __future__ import annotations
import dataclasses

from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
from pathlib import Path
from typing import ClassVar, TypeVar

from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionBounds,
    DatasetInspectionComponentSummary,
    DatasetInspectionConfidence,
    DatasetInspectionDefaults,
    DatasetInspectionHandlerCandidate,
    DatasetInspectionImageFileSummary,
    DatasetInspectionParseSummary,
    DatasetInspectionResultFilePreview,
    DatasetInspectionResultFileSummary,
    DatasetInspectionStatus,
    DatasetInspectionWorkflowAdvice,
    DatasetInspectionWorkspacePreparation,
)

_T = TypeVar("_T")

from polystore.streaming.identity import (
    FixedStreamProducerIdentityKind,
    StreamProducerIdentity,
)
from polystore.streaming.viewer_transport import ViewerStreamProducer

from formbridge.contracts import (
    AGENT_REQUEST_FACTORY_EXCLUDED_METADATA_KEY,
    AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY,
    AGENT_PARAMETER_DESCRIPTION_METADATA_KEY,
    AgentDataclassCliRequest,
    AgentError,
    AgentResultEnvelope,
    AgentResourceRef,
    AgentWarning,
)
from python_introspect import JsonObject, JsonValue
from arraypipe.agent.dto.common import ImageSampleWindowFields, SCHEMA_VERSION
from arraypipe.agent.dto.execution import ExecutionConnectionSpec
from polystore.constants import Backend
from arraypipe.axes.component_filters import ComponentFilters
from arraypipe.agent.capability_transport import tool_name
from arraypipe.dataset_sources.source import DatasetSourceChoice
from arraypipe.runtime.viewer.viewer_streaming_lifecycle import (
    RoiStreamingRequest,
    StreamingViewerLifecycle,
)
from arraypipe.runtime.viewer.viewer_streaming_service import (
    FullWindowImageStreamingRequest,
    ImageStreamingRequest,
)
from arraypipe.dataset_sources.file_inventory import (
    AllFileSelection,
    DatasetFileKind,
    DatasetFileQueryPaginationFields,
    DatasetFileSelectionField,
    ImageFileSelection,
)
from arraypipe.dataset_sources.file_records import (
    DatasetFileRecordIdentityMixin,
    OptionalDatasetVirtualPathFieldsMixin,
)
from arraypipe.dataset_sources.dataset_file_inventory import DatasetFileInventory
from arraypipe.runtime.viewer.viewer_launch import (
    DetachedViewerLaunchFailure,
    ViewerGraphicalSessionUnavailableError,
)
from arraypipe.util.jsonable import JsonableTypeMeta
from arraypipe.registry import KeyedAutoRegistry


COMPONENT_FILTERS_DESCRIPTION = (
    "Accepted values per axis name of the active axis family, for example "
    '{"partition": ["A01", "B02"]}; a file matches when every named axis holds one '
    "of its values."
)


class SelectedDatasetFileQueryTarget(KeyedAutoRegistry, metaclass=JsonableTypeMeta, registry_key="name"):
    """Dataset root used when querying files from a selected dataset manager row.

    Each target is a subclass; ``name`` is its spelling in tool arguments.
    """

    name: ClassVar[str | None]
    is_selected_row_root: ClassVar[bool] = False
    """The query reads the selected row's own root, not a related dataset."""

    @classmethod
    def to_jsonable(cls) -> str:
        if cls.name is None:
            raise TypeError(f"{cls.__name__} is abstract and has no wire name.")
        return cls.name

    @staticmethod
    def named(name: str) -> type[SelectedDatasetFileQueryTarget]:
        target = SelectedDatasetFileQueryTarget.__registry__.get(name)
        if target is None:
            raise ValueError(
                f"Unknown selected-dataset target {name!r}; expected one of "
                f"{tuple(SelectedDatasetFileQueryTarget.__registry__)!r}."
            )
        return target

    @classmethod
    @abstractmethod
    def dataset_root(
        cls,
        selected_row: Mapping[str, JsonValue],
        dataset_root: str,
        state_surface_id: str,
    ) -> tuple[str | None, AgentError | None]:
        """Return the dataset root this target reads from one selected row."""

    @classmethod
    def for_is_selected_row_root_render_payload(cls, row, query, lines) -> None:
        """Answer is_selected_row_root branch for SelectedDatasetFilesRenderer.render_payload."""
        pass

    @classmethod
    def cli_target_flag_prefix(cls):
        """Answer is_selected_row_root branch for SelectedDatasetImagesRenderer.render_payload."""
        return f'--target {cls.name} '

    @classmethod
    def handle_stream_context_dataset_root(cls, kind, selected_dataset) -> str | None:
        """Dispatch behavior for stream_context_dataset_root."""
        return None

    @staticmethod
    def _non_empty_str_field(
        mapping: Mapping[str, JsonValue],
        key: str,
    ) -> str | None:
        value = mapping.get(key)
        return value if isinstance(value, str) and value else None


class SelectedRowRoot(SelectedDatasetFileQueryTarget):
    name = "selected"
    is_selected_row_root = True

    @classmethod
    def dataset_root(cls, selected_row, dataset_root, state_surface_id):
        return dataset_root, None

    @classmethod
    def for_is_selected_row_root_render_payload(cls, row, query, lines) -> None:
        if query.total_count != 0 or row is None:
            return
        if row.output_root and query.dataset_path == row.root:
            lines.append(f'Related output: {row.output_root}')
            lines.append('Next: selected-dataset-files --target output --kind result')

    @classmethod
    def cli_target_flag_prefix(cls):
        return ''


class OutputDatasetRoot(SelectedDatasetFileQueryTarget):
    name = "output"

    @classmethod
    def dataset_root(cls, selected_row, dataset_root, state_surface_id):
        output_root = cls._non_empty_str_field(selected_row, "output_root")
        if output_root:
            return output_root, None
        return None, AgentError(
            code="ui_selected_dataset_output_root_unavailable",
            message="The selected dataset manager row does not expose an output_root.",
            hint=(
                f"Call {tool_name('ui_get_state_surface')}(surface_id="
                f"{state_surface_id!r}) to inspect source/output dataset "
                "relationships."
            ),
        )

    @classmethod
    def handle_stream_context_dataset_root(cls, kind, selected_dataset) -> str | None:
        if not kind.admits(DatasetFileKind.RESULT):
            return None
        selected_row = selected_dataset.selected_dataset or {}
        return cls._non_empty_str_field(selected_row, "source_root") or selected_dataset.dataset_root


class SourceDatasetRoot(SelectedDatasetFileQueryTarget):
    name = "source"

    @classmethod
    def dataset_root(cls, selected_row, dataset_root, state_surface_id):
        return cls._non_empty_str_field(selected_row, "source_root") or dataset_root, None


@dataclass(frozen=True)
class DatasetTarget:
    """How a request opens its dataset: one registered source format, or detection.

    ``source_format`` is the boundary spelling of a
    :class:`~arraypipe.dataset_sources.source.DatasetSourceChoice`
    (``"auto"`` detects the format).
    """

    source_format: str = field(
        default_factory=DatasetSourceChoice.default_source_name,
        kw_only=True,
    )

    def __post_init__(self) -> None:
        DatasetSourceChoice.named(self.source_format)

    @property
    def detects_source_format(self) -> bool:
        return DatasetSourceChoice.named(self.source_format).auto_detected


@dataclass(frozen=True, kw_only=True)
class LocalDatasetTarget(DatasetTarget):
    """Local dataset folder opened with an optional filename pattern override."""

    dataset_path: str
    pattern_format: str | None = None


@dataclass(frozen=True, kw_only=True)
class DatasetFileFilterOptionsMixin(DatasetTarget):
    """Shared kind, substring, and component filters for dataset file requests."""

    kind: DatasetFileSelectionField = ImageFileSelection
    path_contains: str | None = None
    component_filters: ComponentFilters = field(
        default=ComponentFilters(),
        metadata={AGENT_PARAMETER_DESCRIPTION_METADATA_KEY: COMPONENT_FILTERS_DESCRIPTION},
    )


@dataclass(frozen=True, kw_only=True)
class DatasetFileQueryOptionsMixin(
    DatasetFileQueryPaginationFields,
    DatasetFileFilterOptionsMixin,
):
    """Shared pagination and preview bounds for dataset file query requests."""

    include_previews: bool = True
    max_preview_lines: int = 8
    max_preview_bytes: int = 64 * 1024

    def _query_option_tool_arguments(self) -> dict[str, JsonValue]:
        excluded = {
            field_info.name
            for field_info in dataclasses.fields(DatasetFileFilterOptionsMixin)
        }
        return {
            field_info.name: getattr(self, field_info.name)
            for field_info in dataclasses.fields(DatasetFileQueryOptionsMixin)
            if field_info.name not in excluded
        }


@dataclass(frozen=True, kw_only=True)
class DatasetFileTargetFieldsMixin(LocalDatasetTarget):
    """Shared local dataset target with an optional result directory override."""

    result_directory: str | None = None


@dataclass(frozen=True, kw_only=True)
class DatasetFileStreamOptionsMixin(DatasetFileFilterOptionsMixin):
    """Shared viewer streaming options for explicit and selected-dataset stream requests."""

    file_paths: tuple[str, ...] = ()
    viewer_config_key: str = ""
    connection: ExecutionConnectionSpec = field(
        default_factory=ExecutionConnectionSpec,
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )
    fresh_viewer: bool = False


@dataclass(frozen=True, kw_only=True)
class DatasetImageSampleOptionsMixin(ImageSampleWindowFields):
    """Shared spatial sample window and resolution options for dataset image sampling."""

    resolution_index: int | None = None
    max_auto_resolution_size: int = (
        DatasetInspectionDefaults.DEFAULT_MAX_AUTO_RESOLUTION_SIZE
    )
    include_array_values: bool = True


@dataclass(frozen=True, kw_only=True)
class DatasetPathInspectionRequest(LocalDatasetTarget, AgentDataclassCliRequest):
    """Read-only inspection request for a local dataset folder."""

    bounds: DatasetInspectionBounds = field(
        default_factory=DatasetInspectionBounds,
        metadata={AGENT_REQUEST_FACTORY_FLATTENED_METADATA_KEY: True},
    )

    def result_only_auto_detection(
        self,
        service: object,
        *,
        available_types: tuple[str, ...],
        dataset_path: Path,
        bounds: DatasetInspectionBounds,
    ) -> DatasetPathInspectionResult | None:
        """Run result-only inspection when auto-detecting without an explicit pattern."""
        if not self.detects_source_format or self.pattern_format is not None:
            return None
        return service._result_only_inspection(
            request=self,
            available_types=available_types,
            dataset_path=dataset_path,
            bounds=bounds,
        )


@dataclass(frozen=True, kw_only=True)
class DatasetImageSampleRequest(
    DatasetImageSampleOptionsMixin,
    LocalDatasetTarget,
    AgentDataclassCliRequest,
):
    """Request a bounded pixel sample from an image exposed by a dataset."""

    image_path: str


@dataclass(frozen=True)
class DatasetFileQueryRequest(
    DatasetFileQueryOptionsMixin,
    DatasetFileTargetFieldsMixin,
    AgentDataclassCliRequest,
):
    """Query image/result files exposed by a local dataset inventory."""

    def explicit_result_directory_query(
        self,
        service: object,
        dataset_path: Path,
    ) -> DatasetFileQueryResult | None:
        """Execute an explicit result-directory query when requested."""
        if self.result_directory is None:
            return None
        return service._query_explicit_result_directory(self, dataset_path)

    def for_request_query_files_from_inventory(self, file_inventory: DatasetFileInventory):
        """Handle request presence for DatasetInspectionService._query_files_from_inventory."""
        return str(file_inventory.dataset_root) if self.result_directory is not None else None


@dataclass(frozen=True)
class DatasetFileStreamRequest(
    DatasetFileStreamOptionsMixin,
    DatasetFileTargetFieldsMixin,
    AgentDataclassCliRequest,
):
    """Stream image or ROI files exposed by a local dataset inventory to a viewer."""

    context_dataset_path: str | None = field(
        default=None,
        metadata={AGENT_REQUEST_FACTORY_EXCLUDED_METADATA_KEY: True},
    )
    limit: int = 1
    display_config: dict[str, object] | None = None
    source_receipt: AgentResourceRef | None = None

    def apply_display_config(self, config):
        """Overlay this request's display config when one was declared."""
        if self.display_config is None:
            return config
        return config.with_display_config(self.display_config)

    def for_request_stream_files(self, owner, warnings, inventory_dataset_path, context, launch_context) -> DatasetFileStreamResult:
        """Handle request presence for DatasetStreamingService.stream_files."""
        if self.context_dataset_path is not None:
            resolved_dataset_path, path_errors = owner._dataset_inspection_service.resolve_dataset_path(self.dataset_path)
            if path_errors:
                return DatasetFileStreamResult.for_request(
                    self,
                    dataset_path=self.dataset_path,
                    errors=path_errors,
                    warnings=warnings,
                )
            if resolved_dataset_path is None:
                raise RuntimeError('Dataset path resolution returned no path and no error.')
            inventory_dataset_path = resolved_dataset_path
        config = None
        connection = self.connection
        result = DatasetFileStreamResult.for_request(
            self,
            dataset_path=str(inventory_dataset_path),
            detected_source_format=context.source_format,
            handler_class=type(context.handler).__name__,
            parser_class=context.for_context_stream_files(),
            connection=connection,
            requested_paths=self.file_paths,
            warnings=warnings,
        )
        try:
            stream_context = replace(context, dataset_path=inventory_dataset_path)
            config = owner._streaming_config(self)
            connection = replace(self.connection, host=config.host, port=config.port, transport_mode=config.transport_mode, persistent=config.persistent)
            result = replace(result, viewer_type=config.viewer_family.viewer_type(), connection=connection)
            if self.result_directory is not None:
                if not self.kind.only(DatasetFileKind.RESULT) or bool(self.component_filters):
                    raise ValueError("Explicit result-directory streaming requires kind='result' and no acquisition-component filter.")
                result_path = owner._dataset_inspection_service.resolve_readable_path(self.result_directory)
                owner._report_progress('Resolving retained result inventory')
                inventory = owner._dataset_inspection_service.result_directory_inventory(result_path)
                inventory_warnings = context.warnings
            else:
                owner._report_progress('Resolving dataset file inventory')
                inventory, inventory_warnings = owner._dataset_inspection_service.file_inventory(stream_context, kind=AllFileSelection if self.file_paths else self.kind)
            resolved_records = owner._resolve_records(self, inventory)
            image_paths, roi_paths, roi_component_metadata_by_path, skipped_records = owner._streamable_paths(resolved_records)
            if self.result_directory is not None and image_paths and (self.source_receipt is None):
                raise ValueError('Explicit result images require an exact source receipt; artifact filenames do not establish source identity.')
            all_warnings = inventory_warnings
            if skipped_records:
                all_warnings = (*all_warnings, AgentWarning(code='dataset_file_stream_skipped_records', message='Only image records and ROI result artifacts can be streamed to viewers.'))
            if not image_paths and (not roi_paths):
                return replace(result, resolved_records=owner._record_summaries(resolved_records), skipped_records=owner._record_summaries(skipped_records), errors=(AgentError(code='dataset_file_stream_no_streamable_records', message='The resolved dataset file records did not include any streamable images or ROI artifacts.'),), warnings=all_warnings)
            read_backend = stream_context.handler.get_primary_backend(stream_context.dataset_path, stream_context.filemanager)
            if self.result_directory is not None:
                read_backend = Backend.DISK.value
            if self.source_receipt is None:
                image_request_type = ImageStreamingRequest
                source_projection = owner._inventory_source_projection(resolved_records, stream_context)
                producer = None
            else:
                image_request_type = FullWindowImageStreamingRequest
                source_projection, producer = owner._receipt_source_projection(self, resolved_records, stream_context)
            owner._report_progress('Checking managed viewer lifecycle and readiness')
            viewer = StreamingViewerLifecycle.get_or_create_visualizer(filemanager=stream_context.filemanager, config=config, fresh=self.fresh_viewer, ready_timeout=30.0, launch_context=launch_context)
            owner._report_progress('Managed viewer ready; preparing selected artifacts')
            streaming_service = stream_context.streaming_service()
            status_messages: list[str] = []
            record_status = partial(owner._record_stream_status, status_messages)
            if image_paths:
                streaming_service.stream_images(
                    image_request_type.for_viewer(
                        viewer,
                        config=config,
                        status_callback=record_status,
                        error_callback=record_status,
                        filenames=image_paths,
                        read_backend=read_backend,
                        source_projection=source_projection,
                        producer=producer,
                    )
                )
            if roi_paths:
                roi_producer = ViewerStreamProducer.from_identities((StreamProducerIdentity.fixed_output(FixedStreamProducerIdentityKind.MANUAL, record.key) for record in resolved_records if record.for_record_stream_files()))
                roi_streaming_service = context.streaming_service()
                roi_streaming_service.stream_rois(
                    RoiStreamingRequest.for_viewer(
                        viewer,
                        config=config,
                        status_callback=record_status,
                        error_callback=record_status,
                        roi_filenames=roi_paths,
                        component_metadata_by_path=roi_component_metadata_by_path,
                        producer=roi_producer,
                        require_source_metadata=self.result_directory is not None,
                    )
                )
            owner._report_progress('Selected artifacts published and viewer settlement completed')
        except ViewerGraphicalSessionUnavailableError as exc:
            return replace(
                result,
                viewer_type=None if config is None else config.viewer_family.viewer_type(),
                connection=connection,
                errors=(owner.interactive_viewer_unavailable_error(exc, dataset_path=self.dataset_path),),
            )
        except DetachedViewerLaunchFailure as exc:
            return replace(
                result,
                viewer_type=None if config is None else config.viewer_family.viewer_type(),
                connection=connection,
                errors=(owner.detached_viewer_launch_error(exc),),
            )
        except (LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return replace(
                result,
                viewer_type=None if config is None else config.viewer_family.viewer_type(),
                connection=connection,
                errors=(owner.stream_failed_error(exc, dataset_path=self.dataset_path),),
            )
        return replace(result, resolved_records=owner._record_summaries(resolved_records), streamed_image_paths=image_paths, streamed_roi_paths=roi_paths, skipped_records=owner._record_summaries(skipped_records), status_messages=tuple(status_messages), warnings=all_warnings)


@dataclass(frozen=True)
class DatasetFileQueryRecordSummary(DatasetFileRecordIdentityMixin):
    """One unified file record returned by a dataset file query."""

    metadata: JsonObject = field(default_factory=dict)
    file_format: str | None = None
    preview: DatasetInspectionResultFilePreview | None = None

    def render_query_lines(
        self,
        *,
        suffix: str,
        format_text: Callable[[object], str],
        preview_lines: Callable[[DatasetInspectionResultFilePreview | None], list[str]],
    ) -> list[str]:
        """Render compact query summary lines owned by this file record."""
        head = f"- {self.kind.value} {self.key}"
        if self.source_path is not None:
            return [f"{head} -> {self.source_path}{suffix}"]
        if self.full_path is not None:
            return [
                f"{head} type={format_text(self.file_format)} -> {self.full_path}{suffix}",
                *preview_lines(self.preview),
            ]
        return [f"{head}{suffix}"]


@dataclass(frozen=True, kw_only=True)
class DatasetPathRequestedSourceFormatMixin:
    """Shared dataset_path, requested_source_format, detected_source_format declarations."""

    dataset_path: str
    requested_source_format: str
    detected_source_format: str | None = None
    handler_class: str | None = None
    parser_class: str | None = None


@dataclass(frozen=True, kw_only=True)
class DatasetFileQueryResult(DatasetPathRequestedSourceFormatMixin, AgentResultEnvelope):
    """Bounded dataset file query result."""

    result_directory: str | None = None
    total_count: int = 0
    returned_count: int = 0
    offset: int = 0
    limit: int = 0
    truncated_count: int = 0
    records: tuple[DatasetFileQueryRecordSummary, ...] = ()
    errors: tuple[AgentError, ...] = ()
    warnings: tuple[AgentWarning, ...] = ()


@dataclass(frozen=True, kw_only=True)
class DatasetFileStreamResult(DatasetPathRequestedSourceFormatMixin, AgentResultEnvelope):
    """Result from streaming dataset inventory files to a live viewer."""

    viewer_config_key: str = ""
    viewer_type: Enum | None = None
    connection: ExecutionConnectionSpec = field(default_factory=ExecutionConnectionSpec)
    requested_paths: tuple[str, ...] = ()
    resolved_records: tuple[DatasetFileQueryRecordSummary, ...] = ()
    streamed_image_paths: tuple[str, ...] = ()
    streamed_roi_paths: tuple[str, ...] = ()
    skipped_records: tuple[DatasetFileQueryRecordSummary, ...] = ()
    status_messages: tuple[str, ...] = ()

    @classmethod
    def for_request(
        cls,
        request: DatasetFileStreamRequest,
        *,
        dataset_path: str,
        warnings: tuple[AgentWarning, ...],
        detected_source_format: str | None = None,
        handler_class: str | None = None,
        parser_class: str | None = None,
        viewer_type: Enum | None = None,
        connection: ExecutionConnectionSpec = ExecutionConnectionSpec(),
        requested_paths: tuple[str, ...] = (),
        resolved_records: tuple[DatasetFileQueryRecordSummary, ...] = (),
        streamed_image_paths: tuple[str, ...] = (),
        streamed_roi_paths: tuple[str, ...] = (),
        skipped_records: tuple[DatasetFileQueryRecordSummary, ...] = (),
        status_messages: tuple[str, ...] = (),
        errors: tuple[AgentError, ...] = (),
    ) -> DatasetFileStreamResult:
        return cls(
            schema_version=SCHEMA_VERSION,
            dataset_path=dataset_path,
            requested_source_format=request.source_format,
            detected_source_format=detected_source_format,
            handler_class=handler_class,
            parser_class=parser_class,
            viewer_config_key=request.viewer_config_key,
            viewer_type=viewer_type,
            connection=connection,
            requested_paths=requested_paths,
            resolved_records=resolved_records,
            streamed_image_paths=streamed_image_paths,
            streamed_roi_paths=streamed_roi_paths,
            skipped_records=skipped_records,
            status_messages=status_messages,
            errors=errors,
            warnings=warnings,
        )


@dataclass(frozen=True, kw_only=True)
class DatasetPathInspectionResult(
    DatasetPathRequestedSourceFormatMixin,
    AgentResultEnvelope,
):
    """Read-only dataset-folder inspection result."""

    status: DatasetInspectionStatus = DatasetInspectionStatus.ERROR
    confidence: DatasetInspectionConfidence = DatasetInspectionConfidence.NONE
    available_source_formats: tuple[str, ...] = ()
    metadata_handler_class: str | None = None
    root_dir: str | None = None
    compatible_backends: tuple[str, ...] = ()
    available_backends: tuple[str, ...] = ()
    metadata_file_path: str | None = None
    grid_dimensions: tuple[int, int] | None = None
    pixel_size: float | None = None
    image_files: DatasetInspectionImageFileSummary = field(
        default_factory=DatasetInspectionImageFileSummary
    )
    result_files: DatasetInspectionResultFileSummary = field(
        default_factory=DatasetInspectionResultFileSummary
    )
    parse_summary: DatasetInspectionParseSummary = field(
        default_factory=DatasetInspectionParseSummary
    )
    components: tuple[DatasetInspectionComponentSummary, ...] = ()
    source_diagnostics: tuple[JsonObject, ...] = ()
    format_specific_handler_candidates: tuple[DatasetInspectionHandlerCandidate, ...] = ()
    workspace_preparation: DatasetInspectionWorkspacePreparation = field(
        default_factory=DatasetInspectionWorkspacePreparation
    )
    workflow_advice: DatasetInspectionWorkflowAdvice = field(
        default_factory=DatasetInspectionWorkflowAdvice
    )
    errors: tuple[AgentError, ...] = ()
    warnings: tuple[AgentWarning, ...] = ()


@dataclass(frozen=True, kw_only=True)
class DatasetImageSampleResult(
    OptionalDatasetVirtualPathFieldsMixin,
    AgentResultEnvelope,
):
    """Bounded image sample resolved through dataset virtual-workspace metadata."""

    dataset_path: str
    requested_image_path: str
    source_metadata: JsonObject = field(default_factory=dict)
    shape: tuple[int, ...] = ()
    resolution_shape: tuple[int, ...] = ()
    dtype: str | None = None
    minimum: JsonValue = None
    maximum: JsonValue = None
    mean: float | None = None
    requested_resolution_index: int | None = None
    selected_resolution_index: int | None = None
    resolution_count: int | None = None
    downsample_yx: tuple[float, float] | None = None
    statistics_scope: str | None = None
    sample_origin_yx: tuple[int, int] = (0, 0)
    sample_shape: tuple[int, ...] = ()
    sample_included: bool = False
    sample_values: JsonValue = ()
    sample_omitted_reason: str | None = None

    def for_sample_render_payload(self):
        """Handle sample presence for DatasetImageSampleRenderer.render_payload."""
        return '<none>' if self.mean is None else f'{self.mean:.3f}'
