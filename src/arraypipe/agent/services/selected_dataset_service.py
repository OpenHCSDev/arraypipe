"""Agent service for operations on the UI-selected dataset manager row."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from arraypipe.agent.capability_transport import tool_name
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.authoring.ui_identities import DatasetListStateSurfaceIdentity

from formbridge.selection import SelectedItems
from formbridge.contracts import AgentError, AgentWarning
from python_introspect import JsonValue
from arraypipe.agent.dto.dataset_inspection import (
    DatasetPathInspectionRequest,
    SelectedDatasetFileQueryTarget,
)
from formbridge.bridge.dto import (
    UiBridgeConnectionSpec,
    UiStateSurfaceDocument,
    UiStateSurfaceRequest,
)
from arraypipe.agent.dto.dataset_inspection_summary import DatasetInspectionDefaults
from arraypipe.agent.dto.dataset_selected import (
    SelectedDatasetFileQueryRequest,
    SelectedDatasetFileQueryResult,
    SelectedDatasetFileStreamRequest,
    SelectedDatasetFileStreamResult,
    SelectedDatasetImageInspectionRequest,
    SelectedDatasetImageInspectionResult,
    SelectedDatasetImageSampleRequest,
    SelectedDatasetImageSampleResult,
)
from arraypipe.agent.services.dataset_inspection_service import DatasetInspectionService
from arraypipe.agent.services.dataset_streaming_service import DatasetStreamingService
from formbridge.bridge.service import UiBridgeGetStateSurfaceOperation, UiBridgeService
from arraypipe.dataset_sources.file_inventory import DatasetFileSelection


@dataclass(frozen=True, slots=True)
class SelectedDatasetStateResolution:
    selected_dataset: Mapping[str, JsonValue] | None
    warnings: tuple[AgentWarning, ...] = ()
    errors: tuple[AgentError, ...] = ()

    @property
    def dataset_root(self) -> str | None:
        if self.selected_dataset is None:
            return None
        dataset_root = self.selected_dataset.get("root")
        if not isinstance(dataset_root, str):
            return None
        return dataset_root


@dataclass(frozen=True, slots=True)
class SelectedDatasetTargetRoot:
    dataset_root: str
    source_format: str


@dataclass(frozen=True, slots=True)
class SelectedDatasetService:
    """Service-owned selected-dataset operations for MCP/UI agent tools."""

    ui_bridge_service: UiBridgeService
    dataset_inspection_service: DatasetInspectionService
    dataset_streaming_service: DatasetStreamingService

    def inspect_images(
        self,
        request: SelectedDatasetImageInspectionRequest,
        connection: UiBridgeConnectionSpec,
    ) -> SelectedDatasetImageInspectionResult:
        selected_dataset = self.selected_dataset_state(connection)
        if selected_dataset.errors:
            return SelectedDatasetImageInspectionResult(
                schema_version=SCHEMA_VERSION,
                errors=selected_dataset.errors,
                warnings=selected_dataset.warnings,
            )
        target_root, target_error = self.selected_dataset_target_root(
            selected_dataset,
            target=request.target,
            source_format=request.source_format,
        )
        if target_error is not None:
            return SelectedDatasetImageInspectionResult(
                schema_version=SCHEMA_VERSION,
                selected_dataset=dict(selected_dataset.selected_dataset or {}),
                target=request.target,
                errors=(target_error,),
                warnings=selected_dataset.warnings,
            )
        if target_root is None:
            raise RuntimeError(
                "Selected dataset target resolution returned no root and no error."
            )

        inspection = self.dataset_inspection_service.inspect(
            request.to_dataset_path_inspection_request(
                dataset_path=target_root.dataset_root,
                source_format=target_root.source_format,
            )
        )
        return SelectedDatasetImageInspectionResult(
            schema_version=SCHEMA_VERSION,
            selected_dataset=dict(selected_dataset.selected_dataset or {}),
            target=request.target,
            inspection=inspection,
            warnings=selected_dataset.warnings,
        )

    def query_files(
        self,
        request: SelectedDatasetFileQueryRequest,
        connection: UiBridgeConnectionSpec,
    ) -> SelectedDatasetFileQueryResult:
        selected_dataset = self.selected_dataset_state(connection)
        if selected_dataset.errors:
            return SelectedDatasetFileQueryResult(
                schema_version=SCHEMA_VERSION,
                errors=selected_dataset.errors,
                warnings=selected_dataset.warnings,
            )
        target_root, target_error = self.selected_dataset_target_root(
            selected_dataset,
            target=request.target,
            source_format=request.source_format,
        )
        if target_error is not None:
            return SelectedDatasetFileQueryResult(
                schema_version=SCHEMA_VERSION,
                selected_dataset=dict(selected_dataset.selected_dataset or {}),
                target=request.target,
                errors=(target_error,),
                warnings=selected_dataset.warnings,
            )
        if target_root is None:
            raise RuntimeError(
                "Selected dataset target resolution returned no root and no error."
            )

        query = self.dataset_inspection_service.query_files(
            request.to_dataset_file_query_request(
                dataset_path=target_root.dataset_root,
                source_format=target_root.source_format,
            )
        )
        return SelectedDatasetFileQueryResult(
            schema_version=SCHEMA_VERSION,
            selected_dataset=dict(selected_dataset.selected_dataset or {}),
            target=request.target,
            query=query,
            errors=query.errors,
            warnings=(*selected_dataset.warnings, *query.warnings),
        )

    def sample_image(
        self,
        request: SelectedDatasetImageSampleRequest,
        connection: UiBridgeConnectionSpec,
    ) -> SelectedDatasetImageSampleResult:
        selected_dataset = self.selected_dataset_state(connection)
        if selected_dataset.errors:
            return SelectedDatasetImageSampleResult(
                schema_version=SCHEMA_VERSION,
                errors=selected_dataset.errors,
                warnings=selected_dataset.warnings,
            )
        target_root, target_error = self.selected_dataset_target_root(
            selected_dataset,
            target=request.target,
            source_format=request.source_format,
        )
        if target_error is not None:
            return SelectedDatasetImageSampleResult(
                schema_version=SCHEMA_VERSION,
                selected_dataset=dict(selected_dataset.selected_dataset or {}),
                target=request.target,
                errors=(target_error,),
                warnings=selected_dataset.warnings,
            )
        if target_root is None:
            raise RuntimeError(
                "Selected dataset target resolution returned no root and no error."
            )

        image_path = request.image_path
        auto_selected_image_path = image_path is None
        warnings = selected_dataset.warnings
        if image_path is None:
            image_path, auto_warnings, auto_errors = (
                self.first_selected_dataset_image_path(
                    dataset_root=target_root.dataset_root,
                    source_format=target_root.source_format,
                    pattern_format=request.pattern_format,
                )
            )
            warnings = (*warnings, *auto_warnings)
            if auto_errors:
                return SelectedDatasetImageSampleResult(
                    schema_version=SCHEMA_VERSION,
                    selected_dataset=dict(selected_dataset.selected_dataset or {}),
                    target=request.target,
                    auto_selected_image_path=auto_selected_image_path,
                    errors=auto_errors,
                    warnings=warnings,
                )
        if image_path is None:
            raise RuntimeError(
                "Auto-selected image path returned no image and no error."
            )

        sample = self.dataset_inspection_service.sample_image(
            request.to_dataset_image_sample_request(
                dataset_path=target_root.dataset_root,
                image_path=image_path,
                source_format=target_root.source_format,
            )
        )
        return SelectedDatasetImageSampleResult(
            schema_version=SCHEMA_VERSION,
            selected_dataset=dict(selected_dataset.selected_dataset or {}),
            target=request.target,
            image_path=image_path,
            auto_selected_image_path=auto_selected_image_path,
            sample=sample,
            errors=sample.errors,
            warnings=(*warnings, *sample.warnings),
        )

    def stream_files(
        self,
        request: SelectedDatasetFileStreamRequest,
        connection: UiBridgeConnectionSpec,
    ) -> SelectedDatasetFileStreamResult:
        selected_dataset = self.selected_dataset_state(connection)
        if selected_dataset.errors:
            return SelectedDatasetFileStreamResult(
                schema_version=SCHEMA_VERSION,
                errors=selected_dataset.errors,
                warnings=selected_dataset.warnings,
            )
        target_root, target_error = self.selected_dataset_target_root(
            selected_dataset,
            target=request.target,
            source_format=request.source_format,
        )
        if target_error is not None:
            return SelectedDatasetFileStreamResult(
                schema_version=SCHEMA_VERSION,
                selected_dataset=dict(selected_dataset.selected_dataset or {}),
                target=request.target,
                errors=(target_error,),
                warnings=selected_dataset.warnings,
            )
        if target_root is None:
            raise RuntimeError(
                "Selected dataset target resolution returned no root and no error."
            )

        stream = self.dataset_streaming_service.stream_files(
            request.to_dataset_file_stream_request(
                dataset_path=target_root.dataset_root,
                context_dataset_path=self.stream_context_dataset_root(
                    selected_dataset,
                    target=request.target,
                    kind=request.kind,
                ),
                source_format=target_root.source_format,
            ),
            ui_bridge_connection=connection,
        )
        return SelectedDatasetFileStreamResult(
            schema_version=SCHEMA_VERSION,
            selected_dataset=dict(selected_dataset.selected_dataset or {}),
            target=request.target,
            stream=stream,
            errors=stream.errors,
            warnings=(*selected_dataset.warnings, *stream.warnings),
        )

    def selected_dataset_state(
        self,
        connection: UiBridgeConnectionSpec,
    ) -> SelectedDatasetStateResolution:
        state_document = self.ui_bridge_service.invoke(
            UiBridgeGetStateSurfaceOperation,
            UiStateSurfaceRequest(
                surface_id=DatasetListStateSurfaceIdentity.require_value(),
                selection_mode=SelectedItems.name,
            ),
            connection,
        )
        if state_document.errors:
            return SelectedDatasetStateResolution(
                selected_dataset=None,
                errors=state_document.errors,
                warnings=state_document.warnings,
            )

        selected_row, selection_error = self.selected_dataset_row_from_state_surface(
            state_document
        )
        if selection_error is not None:
            return SelectedDatasetStateResolution(
                selected_dataset=None,
                errors=(selection_error,),
                warnings=state_document.warnings,
            )
        if selected_row is None:
            raise RuntimeError("Selected row resolution returned no row and no error.")
        return SelectedDatasetStateResolution(
            selected_dataset=selected_row,
            warnings=state_document.warnings,
        )

    def selected_dataset_target_root(
        self,
        selected_dataset: SelectedDatasetStateResolution,
        *,
        target: type[SelectedDatasetFileQueryTarget],
        source_format: str,
    ) -> tuple[SelectedDatasetTargetRoot | None, AgentError | None]:
        state_surface_id = DatasetListStateSurfaceIdentity.require_value()
        dataset_root = selected_dataset.dataset_root
        if dataset_root is None:
            raise RuntimeError("Selected row dataset_root was validated as a string.")
        resolved_root, error = target.dataset_root(
            selected_dataset.selected_dataset or {}, dataset_root, state_surface_id
        )
        if error is not None:
            return None, error
        dataset_root = resolved_root
        return (
            SelectedDatasetTargetRoot(
                dataset_root=dataset_root,
                source_format=source_format,
            ),
            None,
        )

    @staticmethod
    def selected_dataset_row_from_state_surface(
        state_document: UiStateSurfaceDocument,
    ) -> tuple[Mapping[str, JsonValue] | None, AgentError | None]:
        state_surface_id = DatasetListStateSurfaceIdentity.require_value()
        selected_scope_ids = state_document.selected_scope_ids
        if len(selected_scope_ids) != 1:
            return None, AgentError(
                code="ui_selected_dataset_count_not_one",
                message=(
                    "Expected exactly one selected dataset manager row; "
                    f"found {len(selected_scope_ids)}."
                ),
                hint=(
                    "Select one dataset in the UI, or call "
                    f"{tool_name('ui_get_state_surface')} and then "
                    f"{tool_name('inspect_dataset_path')} for an explicit dataset_root."
                ),
            )

        selected_scope_id = selected_scope_ids[0]
        rows_value = state_document.payload.get("rows")
        if not isinstance(rows_value, list | tuple):
            return None, AgentError(
                code="ui_dataset_manager_state_rows_unavailable",
                message=f"{state_surface_id} did not include a rows collection.",
                hint=(
                    f"Call {tool_name('ui_get_state_surface')}(surface_id="
                    f"{state_surface_id!r}) to inspect the raw UI state."
                ),
            )

        matched_rows = tuple(
            row
            for row in rows_value
            if isinstance(row, Mapping)
            and row.get("scope_id") == selected_scope_id
        )
        if len(matched_rows) != 1:
            return None, AgentError(
                code="ui_selected_dataset_row_not_found",
                message=(
                    f"{state_surface_id} selected_scope_ids did not match "
                    f"exactly one row for scope {selected_scope_id!r}."
                ),
                hint=(
                    f"Refresh {state_surface_id} and verify the UI bridge is "
                    "connected to the intended window."
                ),
            )

        selected_row = matched_rows[0]
        if selected_row.get("selected") is not True:
            return None, AgentError(
                code="ui_selected_dataset_row_inconsistent",
                message=(
                    f"{state_surface_id} returned a matching selected_scope_id "
                    "row whose selected flag was not true."
                ),
                hint=(
                    f"Refresh {state_surface_id} before inspecting selected "
                    "dataset images."
                ),
            )
        if not isinstance(selected_row.get("root"), str) or not selected_row.get(
            "root"
        ):
            return None, AgentError(
                code="ui_selected_dataset_root_unavailable",
                message=(
                    "The selected dataset manager row did not include a usable "
                    "dataset_root."
                ),
                hint=(
                    f"Use {tool_name('ui_get_state_surface')} to inspect the selected "
                    "row payload."
                ),
            )
        return selected_row, None

    def first_selected_dataset_image_path(
        self,
        *,
        dataset_root: str,
        source_format: str,
        pattern_format: str | None,
    ) -> tuple[str | None, tuple[AgentWarning, ...], tuple[AgentError, ...]]:
        inspection = self.dataset_inspection_service.inspect(
            DatasetPathInspectionRequest.from_fields(
                dataset_path=dataset_root,
                source_format=source_format,
                pattern_format=pattern_format,
                max_sample_files=1,
                max_component_values=0,
                max_parse_failure_samples=0,
                max_files_to_parse=(DatasetInspectionDefaults.DEFAULT_MAX_FILES_TO_PARSE),
            )
        )
        if inspection.errors:
            return None, inspection.warnings, inspection.errors
        if inspection.image_files.sampled_records:
            return (
                inspection.image_files.sampled_records[0].virtual_path,
                inspection.warnings,
                (),
            )
        if inspection.image_files.sampled_files:
            return inspection.image_files.sampled_files[0], inspection.warnings, ()
        return (
            None,
            inspection.warnings,
            (
                AgentError(
                    code="ui_selected_dataset_no_sample_image",
                    message=(
                        "The selected dataset did not report any image files to sample."
                    ),
                    hint=(
                        f"Call {tool_name('ui_inspect_selected_dataset_images')} to inspect "
                        "the selected dataset inventory."
                    ),
                    path=dataset_root,
                ),
            ),
        )

    @staticmethod
    def stream_context_dataset_root(
        selected_dataset: SelectedDatasetStateResolution,
        *,
        target: type[SelectedDatasetFileQueryTarget],
        kind: type[DatasetFileSelection],
    ) -> str | None:
        return target.handle_stream_context_dataset_root(kind, selected_dataset)
