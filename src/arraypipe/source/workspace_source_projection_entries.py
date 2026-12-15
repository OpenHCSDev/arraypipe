from __future__ import annotations

from arraypipe.dataset_sources.source import SourceBindingsDeclaration

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from arraypipe.dataset_sources.source_bindings_config import SourceBindingsConfig
from arraypipe.io.virtual_workspace_metadata_schema import WorkspaceMetadataPayload
from arraypipe.dataset_sources.source_metadata_filters import SourceFilterClause
from arraypipe.source.source_workspace_projection import VirtualWorkspaceSourceProjection


@dataclass(frozen=True)
class VirtualWorkspaceSourceProjectionCacheEntry:
    """One projection bound to the exact metadata document that produced it."""

    metadata: WorkspaceMetadataPayload
    projection: VirtualWorkspaceSourceProjection | None
    axis_filtered_projections: dict[str, VirtualWorkspaceSourceProjection] = field(
        default_factory=dict, compare=False, repr=False,
    )
    source_accepted_entries: dict[
        tuple[SourceFilterClause, ...], VirtualWorkspaceSourceProjectionCacheEntry,
    ] = field(default_factory=dict, compare=False, repr=False)

    def accepted_for(
        self, source_bindings: SourceBindingsDeclaration,
    ) -> VirtualWorkspaceSourceProjectionCacheEntry:
        """Bind prepared-source admission to its document and declarations."""
        if self.projection is None:
            return self
        declarations = source_bindings.source_filter_declarations
        if not declarations:
            return self
        admitted = self.source_accepted_entries.get(declarations)
        if admitted is None:
            admitted = VirtualWorkspaceSourceProjectionCacheEntry(
                self.metadata,
                self.projection.filter_by_source_bindings(source_bindings),
            )
            self.source_accepted_entries[declarations] = admitted
        return admitted

    def entry_for_projection(
        self, projection: VirtualWorkspaceSourceProjection,
    ) -> VirtualWorkspaceSourceProjectionCacheEntry | None:
        """Recognize only projections retained by this admitted document."""
        if self.projection is projection:
            return self
        return next((
            entry for entry in self.source_accepted_entries.values()
            if entry.projection is projection
        ), None)

    def partition_by_axes(
        self, axis_ids: Sequence[str],
    ) -> Mapping[str, VirtualWorkspaceSourceProjection]:
        """Derive missing axis views together from this retained document."""
        if self.projection is None:
            raise ValueError("Axis views require an admitted source workspace projection.")
        selected = tuple(dict.fromkeys(axis_ids))
        missing = tuple(
            axis_id for axis_id in selected
            if axis_id not in self.axis_filtered_projections
        )
        if missing:
            self.axis_filtered_projections.update(
                self.projection.partition_by_axes(missing)
            )
        return MappingProxyType({
            axis_id: self.axis_filtered_projections[axis_id] for axis_id in selected
        })


@dataclass(slots=True)
class VirtualWorkspaceSourceProjectionCache:
    """Process-local cache for projections keyed by metadata object identity."""

    projections_by_dataset_root: dict[
        str,
        VirtualWorkspaceSourceProjectionCacheEntry,
    ] = field(default_factory=dict)

    def projection_for(
        self,
        dataset_root: Path,
        metadata: WorkspaceMetadataPayload,
        *,
        source_bindings: SourceBindingsDeclaration | None = None,
    ) -> VirtualWorkspaceSourceProjection | None:
        dataset_key = str(dataset_root)
        cached = self.projections_by_dataset_root.get(dataset_key)
        if cached is None or cached.metadata is not metadata:
            projection = VirtualWorkspaceSourceProjection.from_workspace_metadata_if_available(
                dataset_root,
                metadata,
            )
            cached = VirtualWorkspaceSourceProjectionCacheEntry(metadata, projection)
            self.projections_by_dataset_root[dataset_key] = cached
        return (
            cached.projection
            if source_bindings is None
            else cached.accepted_for(source_bindings).projection
        )

    def filtered_by_axis(
        self,
        projection: VirtualWorkspaceSourceProjection,
        *,
        axis_id: str,
    ) -> VirtualWorkspaceSourceProjection:
        """Reuse axis views only while their admitted document owns the input.

        Runtime overlays and caller-created projections have no retained cache
        authority. Derive them directly instead of retaining old output epochs
        or identifying a released projection by its recyclable object ID.
        """
        return self.partition_by_axes(projection, axis_ids=(axis_id,))[axis_id]

    def partition_by_axes(
        self,
        projection: VirtualWorkspaceSourceProjection,
        *,
        axis_ids: Sequence[str],
    ) -> Mapping[str, VirtualWorkspaceSourceProjection]:
        """Share admitted axis views between compilation and runtime queries."""
        document_entry = self.projections_by_dataset_root.get(projection.workspace_root)
        cached = (
            None if document_entry is None
            else document_entry.entry_for_projection(projection)
        )
        if cached is None:
            return projection.partition_by_axes(axis_ids)
        return cached.partition_by_axes(axis_ids)


# One process-level default: the projection authority owns its cache, so
# callers that do not thread one explicitly (per-axis compile initialization)
# reuse the plate's derived projection instead of re-ingesting its metadata
# document for every axis. Document identity is the invalidation signal.
DEFAULT_SOURCE_PROJECTION_CACHE = VirtualWorkspaceSourceProjectionCache()
