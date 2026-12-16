"""Public viewer streaming service for dataset images and ROI artifacts.

Parametrizes viewer streaming over registered viewer families. Callers provide
UI or agent callbacks; background streaming runs on worker threads.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from objectstate import spawn_thread_with_context
from polystore.filemanager import FileManager
from polystore.roi import load_rois_from_zip
from polystore.streaming.identity import (
    FixedStreamProducerIdentityKind,
    StreamProducerIdentity,
)
from polystore.streaming.viewer_transport import ViewerStreamProducer
from zmqruntime.config import ZMQConfig
from zmqruntime.viewer_protocol import ViewerWireValue
from zmqruntime.viewer_state import ViewerStateManager

from arraypipe.application import Application
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.payload.roi_source_metadata import ROIArchiveSourceMetadata
from arraypipe.payload.runtime_image_values import ImagePayloadMetadata
from arraypipe.payload.runtime_plane_projection import RuntimePlaneAxisValueProjection
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection
from arraypipe.runtime.viewer.viewer_lifecycle import ManagedViewerLifecycleMixin
from arraypipe.runtime.viewer.viewer_streaming_lifecycle import RoiStreamingRequest, ViewerStreamingContext, ViewerStreamingResult
from arraypipe.source.source_image_identity import SourceComponentMetadata
from arraypipe.source.source_workspace_projection import (
    VirtualWorkspaceSourceProjection,
)
from arraypipe.array_steps.stream_component_semantics import (
    StreamComponentMessageExtraAuthority,
)
from arraypipe.array_steps.stream_image_metadata_projector import (
    StreamImagePayloadMetadataProjector,
)
from arraypipe.array_steps.stream_payload_metadata_projector import (
    StreamComponentMetadata,
    StreamSourceComponentMetadataItems,
)
from collections.abc import Sequence
from polystore.streaming.viewer_transport import ViewerStreamSourceIdentity
from zmqruntime.viewer_protocol import ViewerWireMapping
from arraypipe.source.image_metadata_interfaces import ImageMetadataHandler
from arraypipe.payload.runtime_image_loading import ImagePayloadSourceMetadataContext
from arraypipe.runtime.viewer.viewer_streaming_lifecycle import (
    source_filename_candidates_for_image,
    source_filename_candidates_for_roi,
)
from arraypipe.source.source_image_identity import SourceImageIdentity
from arraypipe.source.source_workspace_projection_cache import (
    DatasetRootFileManagerFields,
    WorkspaceSourceProjections,
)
from json import dumps
from dataclasses import replace
from hashlib import sha256


@dataclass(frozen=True, kw_only=True)
class ViewerStreamingSource(
    DatasetRootFileManagerFields,
    ViewerStreamSourceIdentity,
):
    """Source authority for viewer streaming from one initialized dataset."""

    source_handler: DatasetSource

    def source_workspace_projection(self) -> VirtualWorkspaceSourceProjection:
        return WorkspaceSourceProjections.from_dataset_metadata(
            dataset_root=Path(self.dataset_root),
            metadata_handler=self.source_handler.metadata_handler,
            filemanager=self.filemanager,
        ).projection_or_empty()

    def dataset_image_metadata(self) -> ImagePayloadMetadata:
        """Return acquisition-owned calibration for source-pixel coordinates."""
        metadata_handler = self.source_handler.metadata_handler
        if not isinstance(metadata_handler, ImageMetadataHandler):
            raise TypeError(f'Expected ImageMetadataHandler, got {type(metadata_handler).__name__}')
        return ImagePayloadMetadata.for_voxel_spacing(
            metadata_handler.at(self.dataset_root).source_voxel_spacing()
        )

    def calibrated_metadata(
        self, metadata: ImagePayloadMetadata
    ) -> ImagePayloadMetadata:
        """Fill absent spacing from the acquisition without replacing native facts."""
        if metadata.source_voxel_spacing.has_values:
            return metadata
        return metadata.with_source_spatial_context_from(
            self.dataset_image_metadata()
        )

    def load_image(
        self,
        filename: str,
        read_backend: str,
        *,
        source_projection: VirtualWorkspaceSourceProjection,
        component_metadata: ViewerWireMapping,
    ):
        workspace_root = Path(source_projection.workspace_root or self.dataset_root)
        entry = source_projection.for_paths(
            filename, str(workspace_root / filename)
        )
        source_ref = entry.source_ref()
        backend = read_backend if source_ref is None else source_ref.backend
        source_path = entry.resolved_source_path(self.filemanager)
        source_address = (
            source_path
            if source_ref is None
            else str(
                self.filemanager.resolve_address(
                    source_ref.backend_address,
                    backend,
                    base_path=workspace_root,
                )
            )
        )
        image = self.filemanager.load(source_address, backend)
        if source_ref is not None:
            image = source_ref.project_source_axes(image)
        image = entry.project_unbound_payload(image)
        metadata = ImagePayloadSourceMetadataContext(
            source_identity=SourceImageIdentity(
                entry.lookup.full_virtual_path,
                entry.source_metadata() or component_metadata,
            ),
            read_backend=backend,
            filemanager=self.filemanager,
            source_address=source_address,
        ).metadata(image)
        metadata = self.calibrated_metadata(metadata)
        return metadata.payload_with(
            image.data, image.mask
        )

    def for_paths(self, paths: Sequence[str]) -> ViewerStreamingSourcePaths:
        """Bind ordered artifact paths against this dataset source."""
        return ViewerStreamingSourcePaths(
            streaming_source=self,
            stream_paths=tuple(paths),
        )

    def require_projected_image_window(
        self, filename: str, image, source_projection: VirtualWorkspaceSourceProjection
    ) -> None:
        """Validate a request-authored full-window binding against loaded pixels."""
        projection = source_projection.for_paths(
            filename, str(Path(self.dataset_root) / filename)
        ).source_projection()
        if projection is None:
            raise ValueError('Explicit image projection requires a metadata-bearing source.')
        projection.for_projection_require_projected_image_window(image)


@dataclass(frozen=True, slots=True)
class ViewerStreamingSourcePaths:
    """Dataset streaming source bound to one ordered batch of artifact paths."""

    streaming_source: ViewerStreamingSource
    stream_paths: tuple[str, ...]

    def component_metadata_by_path(
        self,
        candidate_names_for_path: Callable[[str], tuple[str, ...]],
        artifact_label: str,
    ) -> dict[str, ViewerWireMapping]:
        parser = self.streaming_source.source_handler.parser
        metadata_by_path: dict[str, ViewerWireMapping] = {}

        for path in self.stream_paths:
            parsed = None
            for candidate in candidate_names_for_path(path):
                parsed = parser.parse_filename(candidate)
                if parsed is not None:
                    break

            if parsed is None:
                raise ValueError(
                    "Could not resolve source-plane metadata for "
                    f"{artifact_label} {path!r}; streaming requires explicit "
                    "component metadata."
                )
            metadata_by_path[path] = dict(parsed.component_wire_mapping())

        return metadata_by_path

    def image_component_metadata_by_path(
        self,
        source_projection: VirtualWorkspaceSourceProjection | None = None,
    ) -> dict[str, ViewerWireMapping]:
        if source_projection is None:
            return self.component_metadata_by_path(
                source_filename_candidates_for_image,
                "image",
            )
        metadata_by_path = {
            path: metadata
            for path in self.stream_paths
            if (
                metadata := source_projection.for_paths(
                    path, str(Path(self.streaming_source.dataset_root) / path)
                ).source_metadata()
            )
            is not None
        }
        missing_paths = tuple(
            path for path in self.stream_paths if path not in metadata_by_path
        )
        if missing_paths:
            metadata_by_path.update(
                self.streaming_source.for_paths(missing_paths).component_metadata_by_path(
                    source_filename_candidates_for_image,
                    "image",
                )
            )
        return metadata_by_path

    def image_source_metadata_items(
        self,
        metadata_by_path: Mapping[str, ViewerWireMapping],
        source_projection: VirtualWorkspaceSourceProjection,
    ) -> StreamSourceComponentMetadataItems:
        """Include declared pixel-plane coordinates, never mere contributors."""
        values = []
        for path in self.stream_paths:
            projection = source_projection.for_paths(
                path, str(Path(self.streaming_source.dataset_root) / path)
            ).source_projection()
            metadata = None if projection is None else projection.image_metadata
            if metadata is not None:
                values.extend(
                    metadata.plane_axis.viewer_stream_metadata_items(
                        metadata,
                        metadata_by_path[path],
                        items_cls=StreamSourceComponentMetadataItems,
                        identity_cls=SourceImageIdentity,
                    )
                )
            else:
                values.append(metadata_by_path[path])
        return StreamSourceComponentMetadataItems.from_values(values)

    def roi_component_metadata_by_path(self) -> dict[str, ViewerWireMapping]:
        return self.component_metadata_by_path(
            source_filename_candidates_for_roi,
            "ROI artifact",
        )


logger = logging.getLogger(__name__)

# Chunk size to prevent file descriptor exhaustion
# Each image creates a shared memory segment (file descriptor on Linux)
CHUNK_SIZE = 50


@dataclass(frozen=True)
class ImageStreamingRequest(ViewerStreamingContext):
    """Request to stream image files to one viewer."""

    filenames: tuple[str, ...]
    read_backend: str
    source_projection: VirtualWorkspaceSourceProjection | None = None
    producer: ViewerStreamProducer | None = None

    def image_plane_projection(self, image) -> RuntimePlaneAxisValueProjection | None:
        """Select only a leading axis proven singleton by its source declaration."""
        return image.metadata.singleton_plane_projection()

    def project_image(self, image):
        """Use the original projection owner for display pixels, masks and lineage."""
        projection = self.image_plane_projection(image)
        if projection is None:
            return image
        return RuntimeSliceProjection.value_for_slice(image, projection)

    def require_image_window(
        self,
        source: ViewerStreamingSource,
        filename: str,
        image,
        projection: VirtualWorkspaceSourceProjection,
    ) -> None:
        """Admit the original source window, including a declared bounded crop."""
        metadata = image.metadata
        shape_yx = metadata.spatial_shape_yx(image)
        if shape_yx is None:
            raise ValueError("Streamed image requires declared spatial Y/X axes.")
        metadata.source_spatial_domain.require_image_window(shape_yx)

    def for_request_stream_images(self, owner: StreamingService):
        """Handle request presence for StreamingService.stream_images."""
        return owner.source.source_workspace_projection() if self.source_projection is None else self.source_projection


@dataclass(frozen=True)
class FullWindowImageStreamingRequest(ImageStreamingRequest):
    """Receipt replay additionally requires its exact full native plane window."""

    def require_image_window(
        self,
        source: ViewerStreamingSource,
        filename: str,
        image,
        projection: VirtualWorkspaceSourceProjection,
    ) -> None:
        super().require_image_window(
            source, filename, image, projection
        )
        source.require_projected_image_window(filename, image, projection)


class StreamingService:
    """Unified service for streaming images/ROIs to viewers.

    Handles all viewer communication in background threads.
    Uses callbacks for caller-owned status updates and error handling.
    """

    def __init__(
        self,
        filemanager: FileManager,
        source_handler: DatasetSource,
        dataset_path: Path,
        transport_config: ZMQConfig | None = None,
    ):
        self.source = ViewerStreamingSource(
            filemanager=filemanager,
            source_handler=source_handler,
            dataset_root=dataset_path,
        )
        self.transport_config = (
            Application.active().zmq_config
            if transport_config is None
            else transport_config
        )

    def _wait_for_viewer_ready(
        self,
        viewer: ManagedViewerLifecycleMixin,
        config: StreamingConfig,
        num_items: int,
    ) -> None:
        """Wait for viewer to be ready, registering as launching if needed."""
        manager = ViewerStateManager.get_instance()

        is_already_running = viewer.runtime_endpoint.wait_ready(
            timeout=0.1,
            require_ready=True,
        )

        # Update queued images for UI display via manager. The QueueTracker
        # will later update counts precisely as images are sent/acked.
        manager.update_queued_images(
            config.viewer_family.wire_value,
            viewer.port,
            num_items,
        )

        if not is_already_running:
            logger.info(
                f"Waiting for {config.viewer_family.display_name} viewer on port {viewer.port} to become ready"
            )

            if not viewer.runtime_endpoint.wait_ready(
                timeout=15.0,
                require_ready=True,
            ):
                # Clear queued count for UI if startup failed
                manager.update_queued_images(
                    config.viewer_family.wire_value,
                    viewer.port,
                    0,
                )
                raise RuntimeError(
                    f"{config.viewer_family.display_name} viewer on port {viewer.port} failed to become ready"
                )

            logger.info(f"{config.viewer_family.display_name} viewer on port {viewer.port} is ready")

    @staticmethod
    def _require_viewer_settled(request: ViewerStreamingContext) -> None:
        """Require receiver-accepted payloads to finish viewer-native mounting."""

        if request.viewer.settle_viewer_state():
            return
        raise RuntimeError(
            "Failed to settle streamed updates for "
            f"{request.config.viewer_family.display_name} viewer on port {request.viewer.port}."
        )

    def _run_streaming_async(
        self,
        request: ViewerStreamingContext,
        *,
        payload_label: str,
        thread_prefix: str,
        action: Callable[[], object],
    ) -> None:
        """Run one streaming operation in a worker thread, forwarding failures to UI callbacks."""
        display_name = request.config.viewer_family.display_name

        def _worker() -> None:
            try:
                action()
            except Exception as error:  # noqa: BLE001 - thread boundary forwards to UI error_callback
                logger.error(
                    "Failed to stream %s to %s: %s", payload_label, display_name, error
                )
                request.status_callback(f"Error: {error}")
                request.error_callback(str(error))

        spawn_thread_with_context(
            _worker,
            name=f"{thread_prefix}_{request.config.viewer_family.wire_value}",
        )

    def stream_images(
        self,
        request: ImageStreamingRequest,
    ) -> ViewerStreamingResult:
        """Load and stream images to a viewer before returning."""
        backend_enum = request.config.viewer_family.backend
        display_name = request.config.viewer_family.display_name
        messages: list[str] = []

        self._wait_for_viewer_ready(
            request.viewer,
            request.config,
            len(request.filenames),
        )

        total_images = len(request.filenames)
        num_chunks = (total_images + CHUNK_SIZE - 1) // CHUNK_SIZE
        logger.info(f"Streaming {total_images} images in {num_chunks} chunks")
        source_projection = (
            request.for_request_stream_images(self)
        )
        source_paths = self.source.for_paths(request.filenames)
        all_metadata_by_path = source_paths.image_component_metadata_by_path(
            source_projection
        )
        viewer_surface = request.config.viewer_surface(
            self.source,
            self.transport_config,
        )
        source_metadata_items = source_paths.image_source_metadata_items(
            all_metadata_by_path, source_projection
        )
        message_authority = StreamComponentMessageExtraAuthority.from_viewer_surface(
            viewer_surface,
            source_metadata_items=source_metadata_items,
        )
        producer = request.producer or ViewerStreamProducer.from_identity(
            manual_image_stream_projection_identity_producer_identity(str(self.source.dataset_root), request.filenames)
        )

        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * CHUNK_SIZE
            end_idx = min(start_idx + CHUNK_SIZE, total_images)
            chunk_filenames = request.filenames[start_idx:end_idx]

            self._record_status(
                request,
                messages,
                f"Loading chunk {chunk_idx + 1}/{num_chunks} "
                f"({len(chunk_filenames)} images)...",
            )

            image_data_list = []
            file_paths = []
            for filename in chunk_filenames:
                image_data = self.source.load_image(
                    filename,
                    request.read_backend,
                    source_projection=source_projection,
                    component_metadata=all_metadata_by_path[filename],
                )
                request.require_image_window(
                    self.source, filename, image_data, source_projection
                )
                image_data_list.append(request.project_image(image_data))
                file_paths.append(filename)

            logger.info(
                f"Loaded chunk {chunk_idx + 1}/{num_chunks}: {len(image_data_list)} images"
            )

            component_order = message_authority.layout.component_order
            for indices in StreamImagePayloadMetadataProjector.partition_indices(
                (image.metadata for image in image_data_list),
                component_order,
            ):
                metadata = (image_data_list[indices[0]]).metadata
                item_fields = StreamImagePayloadMetadataProjector.item_fields(
                    metadata,
                    component_order,
                )
                partition_metadata_by_path = {
                    file_paths[index]: all_metadata_by_path[file_paths[index]]
                    for index in indices
                }
                producer_subset = producer.for_indices(
                    tuple(start_idx + index for index in indices), total_images
                )
                self._save_viewer_stream_batch(
                    payloads=[image_data_list[index].data for index in indices],
                    paths=[file_paths[index] for index in indices],
                    backend_name=backend_enum.value,
                    message_authority=message_authority,
                    producer=producer_subset,
                    partition_metadata_by_path=partition_metadata_by_path,
                    item_fields=item_fields,
                )
            logger.info(
                f"Streamed chunk {chunk_idx + 1}/{num_chunks} to {display_name}"
            )

            if chunk_idx < num_chunks - 1:
                time.sleep(0.1)

        completion_message = f"Streamed {total_images} images to {display_name}"
        logger.info("Successfully %s", completion_message.lower())
        return self._finish_stream(
            request,
            payload_kind="image",
            requested_count=total_images,
            streamed_paths=tuple(request.filenames),
            messages=messages,
            completion_message=completion_message,
        )

    @staticmethod
    def _record_status(
        request: ViewerStreamingContext,
        messages: list[str],
        message: str,
    ) -> None:
        messages.append(message)
        request.status_callback(message)

    def _finish_stream(
        self,
        request: ViewerStreamingContext,
        *,
        payload_kind: str,
        requested_count: int,
        streamed_paths: tuple[str, ...],
        messages: list[str],
        completion_message: str,
    ) -> ViewerStreamingResult:
        self._require_viewer_settled(request)
        self._record_status(request, messages, completion_message)
        return ViewerStreamingResult.for_request(
            request,
            payload_kind=payload_kind,
            requested_count=requested_count,
            streamed_paths=streamed_paths,
            messages=tuple(messages),
        )

    def _save_viewer_stream_batch(
        self,
        *,
        payloads: list[object],
        paths: list[str],
        backend_name: str,
        message_authority: StreamComponentMessageExtraAuthority,
        producer: ViewerStreamProducer,
        partition_metadata_by_path: Mapping[str, StreamComponentMetadata],
        item_fields: Mapping[str, ViewerWireValue],
    ) -> None:
        stream_backend_kwargs = message_authority.viewer_backend_kwargs(
            producer=producer,
            source_metadata=message_authority.path_mapped_source_metadata(
                partition_metadata_by_path,
                item_fields=item_fields,
            ),
        ).with_item_fields(item_fields)
        self.source.filemanager.save_batch(
            payloads,
            paths,
            backend_name,
            **stream_backend_kwargs.to_kwargs(),
        )

    def stream_rois(
        self,
        request: RoiStreamingRequest,
    ) -> ViewerStreamingResult:
        """Load and stream ROI files to a viewer before returning."""
        backend_enum = request.config.viewer_family.backend
        display_name = request.config.viewer_family.display_name
        messages: list[str] = []

        total = len(request.roi_filenames)
        if total == 0:
            return ViewerStreamingResult.for_request(
                request,
                payload_kind="rois",
                requested_count=0,
                streamed_paths=(),
            )

        self._record_status(
            request,
            messages,
            f"Loading {total} ROI file(s) from disk...",
        )

        data_list: list = []
        paths: list[str] = []
        loaded_indices: list[int] = []
        archive_metadata: list[ImagePayloadMetadata | None] = []
        geometric_domains: dict[str, tuple[SourceComponentMetadata, ...]] = {}

        for i, filename in enumerate(request.roi_filenames, 1):
            file_path = Path(self.source.dataset_root) / filename
            rois = load_rois_from_zip(file_path)
            if not rois:
                logger.warning(f"No ROIs found in {file_path.name}")
                continue

            roi_archive = ROIArchiveSourceMetadata(rois)
            metadata = roi_archive.decode()
            if request.require_source_metadata and (
                metadata is None
                or not metadata.source_provenance.represented_source_identities
            ):
                raise ValueError(
                    f"Native ROI source metadata is required to reopen {file_path}; "
                    "artifact filenames do not establish source identity."
                )
            archive_metadata.append(metadata)
            if metadata is not None:
                geometric_domain = roi_archive.source_component_domain(metadata)
                if geometric_domain is not None:
                    geometric_domains[filename] = geometric_domain
            data_list.append(rois)
            paths.append(filename)
            loaded_indices.append(i - 1)

            if i % 5 == 0 or i == total:
                self._record_status(
                    request,
                    messages,
                    f"Loading ROIs: {i}/{total} file(s)...",
                )

        if not data_list:
            message = "No ROIs loaded from any selected files."
            logger.warning(message)
            self._record_status(request, messages, message)
            return ViewerStreamingResult.for_request(
                request,
                payload_kind="rois",
                requested_count=total,
                streamed_paths=(),
                messages=tuple(messages),
            )

        self._wait_for_viewer_ready(
            request.viewer,
            request.config,
            len(paths),
        )

        viewer_surface = request.config.viewer_surface(
            self.source,
            self.transport_config,
        )
        external_paths = [
            path
            for path, metadata in zip(paths, archive_metadata, strict=True)
            if metadata is None
        ]
        if request.component_metadata_by_path:
            missing_metadata = tuple(
                path
                for path in external_paths
                if path not in request.component_metadata_by_path
            )
            if missing_metadata:
                raise ValueError(
                    "ROI streaming received explicit component metadata, but "
                    f"metadata was missing for {missing_metadata!r}."
                )
            metadata_by_path = {
                path: dict(request.component_metadata_by_path[path])
                for path in external_paths
            }
        else:
            metadata_by_path = self.source.for_paths(
                external_paths
            ).roi_component_metadata_by_path()
        metadata_by_path.update(
            (
                path,
                dict(
                    metadata.source_provenance.scalar_source_identity.component_metadata
                    or {}
                ),
            )
            for path, metadata in zip(paths, archive_metadata, strict=True)
            if metadata is not None
        )
        metadata_by_path.update(
            (path, dict(domain[0])) for path, domain in geometric_domains.items()
        )
        source_metadata_items = StreamSourceComponentMetadataItems.from_values(
            component_metadata
            for path in paths
            for component_metadata in geometric_domains.get(path, (metadata_by_path[path],))
        )
        message_authority = StreamComponentMessageExtraAuthority.from_viewer_surface(
            viewer_surface,
            source_metadata_items=source_metadata_items,
        )
        producer = request.producer or ViewerStreamProducer.from_identity(
            StreamProducerIdentity.fixed_output(
                FixedStreamProducerIdentityKind.MANUAL,
                "selected_rois",
            )
        )
        self._record_status(
            request,
            messages,
            f"Streaming {len(paths)} ROI file(s) to {display_name}...",
        )

        payload_metadata = [
            self.source.dataset_image_metadata()
            if metadata is None
            else self.source.calibrated_metadata(metadata)
            for metadata in archive_metadata
        ]
        component_order = message_authority.layout.component_order
        item_fields_by_archive = tuple(
            ROIArchiveSourceMetadata(rois).stream_item_fields(
                metadata,
                StreamImagePayloadMetadataProjector.item_fields(metadata, component_order),
            )
            for rois, metadata in zip(data_list, payload_metadata, strict=True)
        )
        for indices in StreamImagePayloadMetadataProjector.partition_item_fields(item_fields_by_archive):
            item_fields = item_fields_by_archive[indices[0]]
            self._save_viewer_stream_batch(
                payloads=[data_list[index] for index in indices],
                paths=[paths[index] for index in indices],
                backend_name=backend_enum.value,
                message_authority=message_authority,
                producer=producer.for_indices(
                    tuple(loaded_indices[index] for index in indices), total
                ),
                partition_metadata_by_path={
                    paths[index]: metadata_by_path[paths[index]] for index in indices
                },
                item_fields=item_fields,
            )

        completion_message = (
            f"Streamed {len(paths)} ROI file(s) to {display_name} "
            f"on port {request.viewer.port}"
        )
        logger.info(completion_message)
        return self._finish_stream(
            request,
            payload_kind="rois",
            requested_count=total,
            streamed_paths=tuple(paths),
            messages=messages,
            completion_message=completion_message,
        )


OUTPUT_KEY: str = "selected_images"


def manual_image_stream_projection_identity_producer_identity(dataset_root: str, filenames: tuple[str, ...]) -> StreamProducerIdentity:
    """Return the producer identity for this exact selection."""

    canonical_selection = dumps(
        {
            "dataset_root": dataset_root,
            "filenames": sorted(filenames),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    projection_digest = sha256(canonical_selection.encode("utf-8")).hexdigest()
    return replace(
        StreamProducerIdentity.fixed_output(
            FixedStreamProducerIdentityKind.MANUAL,
            OUTPUT_KEY,
        ),
        projection_key=f"{OUTPUT_KEY}_{projection_digest}",
    )
