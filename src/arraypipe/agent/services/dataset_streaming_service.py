"""Agent-facing dataset file streaming service."""

from __future__ import annotations

from arraypipe.application import Application
from arraypipe.agent.dto.viewer import ViewerWindowStateResult
from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.axes.declared_axes import DeclaredAxes
from arraypipe.axes.viewer_component_domain import ViewerComponentValueDomainPayload
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.io.virtual_workspace_source_entries import VirtualWorkspaceSourceProjectionEntries
from arraypipe.payload.runtime_image_values import ImagePayloadMetadata
from arraypipe.payload.runtime_plane_projection import RuntimeSlicePlaneAxis
from arraypipe.runtime.viewer.viewer_launch import (
    DetachedViewerLaunchFailure,
    ViewerGraphicalSessionUnavailableError,
)
from arraypipe.source.plane_address import PlaneAddress
from arraypipe.source.source_image_provenance_planes import SourceImageProvenancePlanes
from arraypipe.source.source_image_provenance import SourceImageProvenance
from arraypipe.source.source_projection import SourcePlaneProjection
from arraypipe.dataset_sources.source_spatial_domain import SourceSpatialDomain
from arraypipe.source.source_workspace_projection import (
    VirtualWorkspaceSourceProjection,
    VirtualWorkspaceSourceProjectionBuilder,
)

from arraypipe.agent.services.dataset_inspection_filename_parser import DatasetInspectionFileQueryProjection
from arraypipe.agent.services.dataset_inspection_policies import DatasetInspectionContext

import json
from dataclasses import dataclass, replace

from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus

from polystore.streaming.viewer_transport import ViewerStreamProducer

from formbridge.contracts import AgentError
from python_introspect import JsonObject
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileStreamRequest,
    DatasetFileStreamResult,
    DatasetPathInspectionRequest,
)
from formbridge.bridge.dto import UiBridgeConnectionSpec
from arraypipe.agent.services.dataset_inspection_service import DatasetInspectionService
from formbridge.bridge.service import DEFAULT_UI_BRIDGE_CONNECTION_SPEC, UiBridgeService
from polystore.constants import Backend
from arraypipe.dataset_sources.file_inventory import DatasetFileInventoryQuery
from arraypipe.source.file_records import DatasetFileRecord


def _active_declared_axes() -> DeclaredAxes:
    """Declarations of the active axis family, as a producer sends them."""
    return DeclaredAxes.of(AxisFamily.active().axes)


@dataclass(frozen=True, slots=True)
class StreamableDatasetFileRecords:
    """Resolved dataset file records bound for streaming projection and summaries."""

    records: tuple[DatasetFileRecord, ...]

    @staticmethod
    def _is_streamable(record: DatasetFileRecord) -> bool:
        return (
            record.streamable_image_path is not None
            or record.streamable_roi_path is not None
        )

    def streamable_count(self) -> int:
        return sum(1 for record in self.records if self._is_streamable(record))

    def limited(self, limit: int) -> tuple[DatasetFileRecord, ...]:
        streamable_records = tuple(
            record for record in self.records if self._is_streamable(record)
        )
        if streamable_records:
            return streamable_records[:limit]
        return self.records[:limit]

    def paths(
        self,
    ) -> tuple[
        tuple[str, ...],
        tuple[str, ...],
        dict[str, JsonObject],
        tuple[DatasetFileRecord, ...],
    ]:
        image_paths: list[str] = []
        roi_paths: list[str] = []
        roi_component_metadata_by_path: dict[str, JsonObject] = {}
        skipped_records: list[DatasetFileRecord] = []
        for record in self.records:
            if not self._is_streamable(record):
                skipped_records.append(record)
                continue
            image_path = record.streamable_image_path
            roi_path = record.streamable_roi_path
            if image_path is not None:
                image_paths.append(image_path)
            elif roi_path is not None:
                roi_paths.append(roi_path)
                if record.metadata:
                    roi_component_metadata_by_path[roi_path] = dict(record.metadata)
        return (
            tuple(image_paths),
            tuple(roi_paths),
            roi_component_metadata_by_path,
            tuple(skipped_records),
        )

    def summaries(self):
        return tuple(
            DatasetInspectionFileQueryProjection.record(
                record,
                include_preview=False,
                max_preview_lines=0,
                max_preview_bytes=0,
            )
            for record in self.records
        )

    def inventory_source_projection(
        self,
        context: DatasetInspectionContext,
    ) -> VirtualWorkspaceSourceProjection | None:
        """Carry inventory-owned physical image identities into viewer loading."""
        builder = DatasetStreamingService._new_source_projection_builder(context)
        projections = {}
        for record in self.records:
            image_path = record.streamable_image_path
            if image_path is None:
                continue
            record.for_record_inventory_source_projection(
                image_path, builder, projections
            )
        projection = DatasetStreamingService._finalize_source_projection(
            builder, projections
        )
        return projection if builder.workspace_source_refs else None


class DatasetStreamingService:
    """Stream dataset inventory records to managed viewers through public core APIs."""

    def __init__(
        self,
        dataset_inspection_service: DatasetInspectionService,
        ui_bridge_service: UiBridgeService,
    ) -> None:
        self._dataset_inspection_service = dataset_inspection_service
        self._ui_bridge_service = ui_bridge_service

    def stream_files(
        self,
        request: DatasetFileStreamRequest,
        *,
        ui_bridge_connection: UiBridgeConnectionSpec = DEFAULT_UI_BRIDGE_CONNECTION_SPEC,
    ) -> DatasetFileStreamResult:
        self._report_progress("Resolving viewer launch context")
        launch_context = self._ui_bridge_service.viewer_launch_context(
            ui_bridge_connection
        )
        context_dataset_path = request.context_dataset_path or request.dataset_path
        self._report_progress("Resolving physical dataset source context")
        context, errors, warnings = self._dataset_inspection_service.open_context(
            DatasetPathInspectionRequest(
                dataset_path=context_dataset_path,
                source_format=request.source_format,
                pattern_format=request.pattern_format,
            )
        )
        if errors:
            return DatasetFileStreamResult.for_request(
                request,
                dataset_path=request.dataset_path,
                errors=errors,
                warnings=warnings,
            )
        if context is None:
            raise RuntimeError(
                "Dataset context resolution returned no context and no error."
            )

        inventory_dataset_path = context.dataset_path
        return request.for_request_stream_files(self, warnings, inventory_dataset_path, context, launch_context)

    @staticmethod
    def _report_progress(message: str) -> None:
        """Use the original request-local relay, without a viewer observer/store."""
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES, message,
        ).publish()

    def _record_stream_status(self, messages: list[str], message: str) -> None:
        """Preserve the original receipt while relaying its core-owned stage."""
        messages.append(message)
        self._report_progress(message)

    @staticmethod
    def _new_source_projection_builder(
        context: DatasetInspectionContext,
    ) -> VirtualWorkspaceSourceProjectionBuilder:
        return VirtualWorkspaceSourceProjectionBuilder(
            context.handler.metadata_handler.at(context.dataset_path).source_workspace_root()
        )

    @staticmethod
    def _finalize_source_projection(
        builder: VirtualWorkspaceSourceProjectionBuilder,
        projections,
    ) -> VirtualWorkspaceSourceProjection:
        builder.ingest_source_projections(
            VirtualWorkspaceSourceProjectionEntries(projections)
        )
        return builder.projection()

    def _receipt_source_projection(
        self,
        request: DatasetFileStreamRequest,
        records: tuple[DatasetFileRecord, ...],
        context: DatasetInspectionContext,
    ) -> tuple[VirtualWorkspaceSourceProjection | None, ViewerStreamProducer | None]:
        """Project canonical historical bindings without replacing native pixel facts."""
        resource = request.source_receipt
        if resource is None:
            return None, None
        if resource.path is None or resource.sha256 is None:
            raise ValueError(
                "Image source receipt requires a physical path and SHA256."
            )
        path = self._dataset_inspection_service.resolve_readable_path(resource.path)
        if resource.uri != path.as_uri() or resource.mime_type != "application/json":
            raise ValueError(
                "Image source receipt requires its exact physical JSON URI."
            )
        data = context.filemanager.read_verified_source_bytes(
            path,
            Backend.DISK.value,
            base_path=path.parent,
            expected_sha256=resource.sha256,
        )
        if resource.size_bytes is not None and resource.size_bytes != len(data):
            raise ValueError(
                "Image source receipt byte count conflicts with its resource."
            )
        state = ViewerWindowStateResult.from_mapping(json.loads(data))
        builder = self._new_source_projection_builder(context)
        projections = {}
        producers = []
        image_records = tuple(
            streamable
            for record in records
            for streamable in record.as_streamable_record_tuple()
        )
        if not image_records:
            raise ValueError(
                "Image source receipt requires at least one resolved image."
            )
        for image_record in image_records:
            image_path = image_record.streamable_image_path
            source_ref = image_record.require_image_source_ref()
            record, producer = state.image_payload_binding_for(image_path)
            producers.append(producer)
            plane_domain = ViewerComponentValueDomainPayload.from_ordered_wire_mapping(
                record.summary.require_plane_components(),
                declared_axes=_active_declared_axes(), context="image receipt plane coordinates",
            )
            planes = SourceImageProvenancePlanes.from_component_domain(
                path=image_path,
                fixed_components=record.components,
                aggregate_components=plane_domain.to_wire_mapping(),
                plane_count=record.summary.full_image_plane_count,
            )
            domain = record.summary.source_domain
            first_components = planes.component_metadata[0]
            projection = SourcePlaneProjection(
                address=PlaneAddress(
                    (component, first_components[component.name])
                    for component in AxisFamily.active().axes
                ),
                ref=source_ref,
                source_metadata=first_components,
                image_metadata=ImagePayloadMetadata(
                    plane_axis=RuntimeSlicePlaneAxis,
                    source_provenance=SourceImageProvenance(
                        source_path=image_path,
                        source_component_metadata=record.components,
                        source_image_provenance_planes=planes,
                    ),
                    source_spatial_domain=SourceSpatialDomain(
                        origin_yx=domain.origin_yx,
                        source_shape_yx=domain.source_shape_yx,
                    ),
                    source_voxel_spacing=record.summary.voxel_spacing,
                ),
            )
            builder.record_workspace_source_path(image_path, projection.ref)
            builder.record_source_metadata(image_path, projection.source_metadata)
            projections[image_path] = projection
        return (
            self._finalize_source_projection(builder, projections),
            ViewerStreamProducer.from_identities(producers),
        )

    @staticmethod
    def interactive_viewer_unavailable_error(
        exception: ViewerGraphicalSessionUnavailableError,
        *,
        dataset_path: str,
    ) -> AgentError:
        return AgentError.from_exception(
            "interactive_viewer_unavailable",
            exception,
            hint=(
                f"Start the {Application.active().display_name} GUI in an interactive desktop session and "
                "retry. The standalone tool will use its validated UI bridge "
                "descriptor automatically."
            ),
            path=dataset_path,
        )

    @staticmethod
    def detached_viewer_launch_error(
        exception: DetachedViewerLaunchFailure,
    ) -> AgentError:
        return AgentError.from_exception(
            "dataset_file_stream_failed",
            exception,
            hint=(
                "The bounded tail of the detached viewer launch log is included "
                "in this error. Inspect the structured path for the complete log."
            ),
            path=str(exception.log_file),
        )

    @staticmethod
    def stream_failed_error(
        exception: Exception,
        *,
        dataset_path: str,
    ) -> AgentError:
        return AgentError.from_exception(
            "dataset_file_stream_failed",
            exception,
            path=dataset_path,
        )

    @staticmethod
    def _streaming_config(request: DatasetFileStreamRequest) -> StreamingConfig:
        config_key = request.viewer_config_key or StreamingConfig.default_config_key()
        config_type = StreamingConfig.config_type_for_key(config_key)
        values = {
            "enabled": True,
            **request.connection.specified_runtime_arguments(),
        }
        return request.apply_display_config(config_type(**values))

    @staticmethod
    def streamable_records(
        records: tuple[DatasetFileRecord, ...],
    ) -> StreamableDatasetFileRecords:
        """Bind resolved dataset file records for streaming projections and summaries."""
        return StreamableDatasetFileRecords(records)

    @classmethod
    def _resolve_records(
        cls,
        request: DatasetFileStreamRequest,
        inventory,
    ) -> tuple[DatasetFileRecord, ...]:
        kinds = request.kind.kinds
        if request.file_paths:
            return tuple(
                inventory.require_stream_record(file_path, kinds=kinds)
                for file_path in request.file_paths
            )
        requested_limit = max(0, int(request.limit))
        if requested_limit == 0:
            return ()

        inventory_query = DatasetFileInventoryQuery(
            kinds=kinds,
            path_contains=request.path_contains,
            component_filters=request.component_filters,
            offset=0,
            limit=requested_limit,
        )
        query = inventory.query_files(inventory_query)
        query_records = StreamableDatasetFileRecords(query.records)
        if (
            query_records.streamable_count() < requested_limit
            and query.truncated_count
        ):
            query = inventory.query_files(
                replace(inventory_query, limit=query.total_count)
            )
            query_records = StreamableDatasetFileRecords(query.records)
        return query_records.limited(requested_limit)
