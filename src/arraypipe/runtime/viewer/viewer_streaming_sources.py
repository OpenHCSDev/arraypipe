from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from polystore.streaming.viewer_transport import ViewerStreamSourceIdentity
from zmqruntime.viewer_protocol import ViewerWireMapping

from arraypipe.dataset_sources.image_metadata_interfaces import ImageMetadataHandler
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.payload.runtime_image_loading import ImagePayloadSourceMetadataContext
from arraypipe.payload.runtime_image_values import ImagePayloadMetadata
from arraypipe.runtime.viewer.viewer_streaming_lifecycle import (
    StreamingSourceFilenameAuthority,
)
from arraypipe.source.source_image_identity import SourceImageIdentity
from arraypipe.source.source_workspace_projection import (
    VirtualWorkspaceSourceProjection,
)
from arraypipe.source.source_workspace_projection_cache import (
    DatasetRootFileManagerFields,
    WorkspaceSourceProjections,
)
from arraypipe.steps.stream_payload_metadata_projector import (
    StreamSourceComponentMetadataItems,
)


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
                StreamingSourceFilenameAuthority.source_filename_candidates_for_image,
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
                    StreamingSourceFilenameAuthority.source_filename_candidates_for_image,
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
            StreamingSourceFilenameAuthority.source_filename_candidates_for_roi,
            "ROI artifact",
        )
