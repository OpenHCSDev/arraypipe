from __future__ import annotations

from arraypipe.dataset_sources.source import SourceBindingsDeclaration

from arraypipe.io.virtual_workspace_source_entries import VirtualWorkspaceSourceProjectionEntries

from arraypipe.context.processing_context import ExecutingContext, RuntimeDomainCache

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from arraypipe.dataset_sources.source_bindings_config import SourceBindingsConfig
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.io.virtual_workspace_metadata_schema import (
    WorkspaceMetadataPayload,
)
from arraypipe.util.source_path_identity import source_path_identity_key
from arraypipe.source.source_projection_set import SourceProjectionMetadataSerializer
from arraypipe.source.source_workspace_projection import (
    VirtualWorkspaceSourceProjection,
)
from arraypipe.source.workspace_source_projection_entries import (
    DEFAULT_SOURCE_PROJECTION_CACHE,
    VirtualWorkspaceSourceProjectionCache,
)
from polystore.filemanager import FileManager



@dataclass(frozen=True, kw_only=True)
class DatasetRootFileManagerFields:
    """Shared dataset root path and FileManager fields."""

    __slots__ = ()

    dataset_root: Path
    filemanager: FileManager


@dataclass(frozen=True)
class WorkspaceSourceProjections(DatasetRootFileManagerFields, RuntimeDomainCache):
    @classmethod
    def create_for_context(cls, context: ExecutingContext) -> WorkspaceSourceProjections:
        return cls.from_context(context)

    """Projection authority for source-workspace metadata owned by a plate handler."""

    metadata_handler: MetadataHandler
    cache: VirtualWorkspaceSourceProjectionCache | None = None
    source_bindings: SourceBindingsDeclaration | None = None
    _workspace_metadata_handler: WorkspaceMetadataHandler | None = field(
        default=None, init=False, compare=False, repr=False,
    )

    @classmethod
    def from_context(
        cls,
        context: ExecutingContext,
        *,
        cache: VirtualWorkspaceSourceProjectionCache | None = None,
    ) -> WorkspaceSourceProjections:
        source_handler = context.require_source_handler()
        source_bindings = source_handler.source_bindings_still_required()
        return RuntimeWorkspaceSourceProjections(
            dataset_root=context.require_dataset_root(),
            metadata_handler=source_handler.metadata_handler,
            filemanager=context.filemanager,
            cache=DEFAULT_SOURCE_PROJECTION_CACHE if cache is None else cache,
            context=context,
            source_bindings=source_bindings,
        )

    @classmethod
    def from_dataset_metadata(
        cls,
        *,
        dataset_root: Path,
        metadata_handler: MetadataHandler,
        filemanager: FileManager,
        cache: VirtualWorkspaceSourceProjectionCache | None = None,
        source_bindings: SourceBindingsDeclaration | None = None,
    ) -> WorkspaceSourceProjections:
        """Build projection authority from the dataset-level metadata owners."""

        return cls(
            dataset_root=dataset_root,
            metadata_handler=metadata_handler,
            filemanager=filemanager,
            cache=DEFAULT_SOURCE_PROJECTION_CACHE if cache is None else cache,
            source_bindings=source_bindings,
        )

    def is_bound_to_context(self, context: ExecutingContext) -> bool:
        """Compare actual owners, never identities of already-released objects."""
        if not context.matches_workspace_owner(
            dataset_root=self.dataset_root,
            metadata_handler=self.metadata_handler,
            filemanager=self.filemanager,
        ):
            return False
        return self.source_bindings == context.require_source_handler().source_bindings_still_required()

    def metadata_handlers(self) -> tuple[MetadataHandler, ...]:
        """Observe workspace eligibility live while retaining admitted providers."""
        handlers, workspace_handler = self.metadata_handler.at(self.dataset_root).workspace_metadata_handlers(
            self.filemanager,
            self._workspace_metadata_handler,
        )
        if workspace_handler is not self._workspace_metadata_handler:
            object.__setattr__(self, "_workspace_metadata_handler", workspace_handler)
        return handlers

    def metadata_documents(self) -> tuple[WorkspaceMetadataPayload, ...]:
        documents: list[WorkspaceMetadataPayload] = []
        for metadata_handler in self.metadata_handlers():
            metadata = metadata_handler.at(self.dataset_root).source_workspace_metadata_document(
                )
            if metadata is None:
                continue
            if not isinstance(metadata, Mapping):
                raise RuntimeError(
                    "Source workspace metadata document must be a mapping."
                )
            documents.append(metadata)
        return tuple(documents)

    def _projection_for_axis(
        self,
        projection: VirtualWorkspaceSourceProjection,
        *,
        axis_id: str,
    ) -> VirtualWorkspaceSourceProjection:
        """Derive an explicitly requested axis from this source owner."""
        if self.cache is None:
            return projection.filtered_by_axis(axis_id=axis_id)
        return self.cache.filtered_by_axis(projection, axis_id=axis_id)

    def projection_if_available(
        self, *, axis_id: str | None = None,
    ) -> VirtualWorkspaceSourceProjection | None:
        workspace_root = self.metadata_handler.at(self.dataset_root).source_workspace_root()
        for metadata in self.metadata_documents():
            if self.cache is None:
                projection = VirtualWorkspaceSourceProjection.from_workspace_metadata_if_available(
                    workspace_root,
                    metadata,
                )
                if projection is not None and self.source_bindings is not None:
                    projection = projection.filter_by_source_bindings(
                        self.source_bindings
                    )
            else:
                projection = self.cache.projection_for(
                    workspace_root, metadata, source_bindings=self.source_bindings,
                )
            if projection is None:
                continue
            return (
                projection
                if axis_id is None
                else self._projection_for_axis(projection, axis_id=axis_id)
            )
        return None

    def projection_or_empty(
        self, *, axis_id: str | None = None,
    ) -> VirtualWorkspaceSourceProjection:
        projection = self.projection_if_available(axis_id=axis_id)
        if projection is not None:
            return projection
        return VirtualWorkspaceSourceProjection.empty(self.dataset_root)


@dataclass(frozen=True)
class RuntimeWorkspaceSourceProjections(
    WorkspaceSourceProjections
):
    """Read completed same-plate outputs from their execution observation owner."""

    context: ExecutingContext = field(kw_only=True, compare=False, repr=False)

    def is_bound_to_context(self, context: ExecutingContext) -> bool:
        return self.context is context and super(
            RuntimeWorkspaceSourceProjections, self
        ).is_bound_to_context(context)

    def projection_if_available(
        self, *, axis_id: str | None = None,
    ) -> VirtualWorkspaceSourceProjection | None:
        projection = super(
            RuntimeWorkspaceSourceProjections, self
        ).projection_if_available()
        produced_entries = tuple(
            entries
            for target, entries in (
                self.context.completed_step_outputs.source_projection_entries_by_target.items()
            )
            if isinstance(entries, VirtualWorkspaceSourceProjectionEntries)
            and source_path_identity_key(target.dataset_root)
            == source_path_identity_key(self.dataset_root)
            and not entries.is_empty
        )
        if not produced_entries:
            if projection is None:
                return None
            return (
                projection
                if axis_id is None
                else self._projection_for_axis(projection, axis_id=axis_id)
            )
        built = VirtualWorkspaceSourceProjection.from_accepted_subdirectories(
            self.dataset_root,
            tuple(
                (
                    SourceProjectionMetadataSerializer.workspace_fields(
                        entries.projection_paths
                    ),
                    entries,
                )
                for entries in produced_entries
            ),
            base_projection=projection,
        )
        return (
            built
            if axis_id is None
            else self._projection_for_axis(built, axis_id=axis_id)
        )


def _resolve_virtual_source_path(
    context: ExecutingContext, source_path: str | Path, filemanager: FileManager
) -> Path | None:
    projection = WorkspaceSourceProjections.for_context(context).projection_if_available()
    if projection is None:
        return None
    raw_path = str(source_path)
    return Path(
        projection.for_paths(raw_path, raw_path).resolved_source_path(filemanager)
    ).resolve(strict=False)


ExecutingContext.register_virtual_source_path_resolver(_resolve_virtual_source_path)
