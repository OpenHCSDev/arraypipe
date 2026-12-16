"""Project OpenHCS virtual-workspace metadata for runtime source binding."""

from __future__ import annotations

from arraypipe.components.parser_metaprogramming import FilenameParseResult
from arraypipe.dataset_sources.filename_parser import FilenameParser
from arraypipe.source.plane_address import PlaneAddress
from arraypipe.source.source_binding_payload import apply_loaded_payload

from arraypipe.dataset_sources.source import SourceBindingsDeclaration

from arraypipe.axes.axis_declarations import AxisFamily, GridAddressed
from arraypipe.dataset_sources.source_bindings_config import SourceBindingsConfig
from arraypipe.io.virtual_workspace_metadata_schema import (
    VirtualWorkspaceMapping,
    WorkspaceMetadataPayload,
    WorkspaceMetadataSubdirectories,
)
from arraypipe.io.virtual_workspace_source_entries import VirtualWorkspaceSourceProjectionEntries
from arraypipe.io.virtual_workspace_source_metadata_entries import VirtualWorkspaceSourceMetadataEntries
from arraypipe.payload.runtime_image_loading import ImagePayloadSourceMetadataContext
from arraypipe.payload.runtime_image_values import ImagePayload, ImagePayloadMetadata
from arraypipe.payload.runtime_plane_projection import (
    RuntimeSlicePlaneAxis,
    SourceBindingPlaneAxis,
)
from arraypipe.dataset_sources.source_bindings import SOURCE_BINDING_ALIAS_METADATA_FIELD
from arraypipe.source.source_image_identity import SourceImageIdentity
from arraypipe.dataset_sources.source_matching import (
    source_component_metadata_values,
    source_metadata_value,
    source_metadata_values_equal,
)
from arraypipe.dataset_sources.source_metadata import SourceMetadataFields, SourceMetadataMapping
from arraypipe.util.source_path_identity import (
    source_path_identity,
    source_path_identity_key,
    source_path_join,
)
from arraypipe.source.source_projection import (
    SourceProjection,
    require_source_pixel_ref,
)
from arraypipe.dataset_sources.workspace_path_lookup import VirtualWorkspacePathLookup




from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar

from polystore.constants import Backend
from polystore.virtual_workspace import SourcePixelRef



class SourceSchemaFilenameParser(FilenameParser):
    """Parser for normalized filenames emitted by source-schema materialization."""

    def __init__(self, filemanager=None, pattern_format=None):
        super().__init__()
        self.filemanager = filemanager
        self.pattern_format = pattern_format

    @classmethod
    def can_parse(cls, filename: str) -> bool:
        return PlaneAddress.from_filename(filename) is not None

    def parse_filename(self, filename: str) -> FilenameParseResult | None:
        parsed = PlaneAddress.from_filename(filename)
        if parsed is None:
            return None
        return FilenameParseResult(
            parsed.address.parsed_component_values(),
            extension=parsed.extension,
        )

    def extract_component_coordinates(self, component_value: str) -> tuple[str, str]:
        """Row and column of a grid-addressed value; one row for any other value."""

        grid_axes = AxisFamily.active().with_role(GridAddressed)
        if grid_axes and grid_axes[0].grid_index(component_value) is not None:
            return grid_axes[0].grid_coordinates(component_value)
        return str(component_value), ""

    def construct_filename(self, components: FilenameParseResult) -> str:
        address = PlaneAddress.from_component_values(
            (component, components.required_value(component))
            for component, _value in components.declared_values()
        )
        return address.filename(extension=components.extension)


LookupValueT = TypeVar("LookupValueT")


@dataclass(frozen=True, slots=True)
class VirtualWorkspaceLookupView:
    """One virtual-workspace path lookup bound to its source projection."""

    projection: VirtualWorkspaceSourceProjection
    lookup: VirtualWorkspacePathLookup

    def first_value(
        self,
        mapping: Mapping[str, LookupValueT],
    ) -> LookupValueT | None:
        """Return the first mapped value for this virtual/full path pair."""
        for key in self.lookup.candidates():
            value = mapping.get(key)
            if value is not None:
                return value
        return None

    def source_ref(self) -> SourcePixelRef | None:
        """Return the complete backend-owned source reference for this path."""
        return self.first_value(self.projection.source_refs_by_virtual_path)

    def source_path(self) -> str:
        """Return the opaque backend address represented by this virtual path."""
        source_ref = self.source_ref()
        if source_ref is None:
            return self.lookup.full_virtual_path
        return source_ref.backend_address

    def logical_path(self) -> str:
        """Use the declared workspace identity independently of I/O spelling."""
        source_projection = self.require_source_projection()
        projections_by_path = self.projection.source_projections_by_virtual_path
        workspace_root = self.projection.workspace_root
        for path in self.lookup.candidates():
            if projections_by_path.get(path) is not source_projection:
                continue
            declared_path = source_path_identity(path)
            if workspace_root is not None and declared_path.is_relative_to(
                workspace_root
            ):
                relative_path = str(declared_path.relative_to(workspace_root))
                if projections_by_path.get(relative_path) is source_projection:
                    return relative_path
            return path
        raise RuntimeError("Admitted workspace projection has no declared path.")

    def resolved_source_path(self, filemanager: FileManagerLike) -> str:
        """Resolve one mapped source through its declared storage backend."""
        source_ref = self.source_ref()
        if source_ref is None:
            return self.lookup.full_virtual_path
        if self.projection.workspace_root is None:
            raise ValueError(
                "Virtual workspace source resolution requires a workspace root."
            )
        return str(
            filemanager.resolve_address(
                source_ref.backend_address,
                source_ref.backend,
                base_path=self.projection.workspace_root,
            )
        )

    def source_projection(self) -> SourceProjection | None:
        """Return the nominal source projection represented by this virtual path."""
        return self.first_value(self.projection.source_projections_by_virtual_path)

    def require_source_projection(self) -> SourceProjection:
        """Return the nominal projection or fail at the workspace boundary."""
        source_projection = self.source_projection()
        if source_projection is None:
            raise ValueError(
                "Virtual workspace source path has no declared source_projection: "
                f"{self.lookup.virtual_path!r}."
            )
        return source_projection

    def project_payload(self, payload: RuntimeArrayData) -> RuntimeArrayData:
        """Carry one nominal source projection into runtime payload provenance."""
        source_projection = self.require_source_projection()
        source_metadata = self.source_metadata()
        return VirtualWorkspaceImagePayloadProjection(
            source_metadata=source_metadata,
            source_alias=source_projection.source_alias,
            persisted_metadata=source_projection.image_metadata,
        ).apply(payload)

    def project_unbound_payload(self, payload: RuntimeArrayData) -> RuntimeArrayData:
        """Carry workspace source metadata without requiring a step binding."""
        source_metadata = self.source_metadata()
        source_projection = self.source_projection()
        source_alias = (
            None
            if source_metadata is None
            else source_metadata_value(
                source_metadata,
                SOURCE_BINDING_ALIAS_METADATA_FIELD,
            )
        )
        return VirtualWorkspaceImagePayloadProjection(
            source_metadata=source_metadata,
            source_alias=source_alias,
            persisted_metadata=(
                None if source_projection is None else source_projection.image_metadata
            ),
        ).apply(payload)

    def source_metadata(self) -> SourceMetadataMapping | None:
        """Return source metadata represented by this virtual workspace path."""
        metadata_by_path = self.projection.source_metadata_by_path
        metadata = self.first_value(metadata_by_path)
        if metadata is not None:
            return metadata
        source_path = self.source_path()
        metadata = metadata_by_path.get(source_path)
        if metadata is not None:
            return metadata
        for virtual_path in self.virtual_paths_for_source_path():
            metadata = metadata_by_path.get(virtual_path)
            if metadata is not None:
                return metadata
            metadata = metadata_by_path.get(
                self.projection.for_virtual_path(virtual_path).loadable_path
            )
            if metadata is not None:
                return metadata
            metadata = source_schema_filename_metadata(virtual_path)
            if metadata is not None:
                return metadata
        for key in self.lookup.candidates():
            metadata = source_schema_filename_metadata(key)
            if metadata is not None:
                return metadata
        return None

    def virtual_paths_for_source_path(self) -> tuple[str, ...]:
        """Return virtual paths whose physical source path matches this lookup."""
        source_path_identities = frozenset(
            source_path_identity_key(candidate) for candidate in self.lookup.candidates()
        )
        return tuple(
            virtual_path
            for virtual_path, source_ref in self.projection.source_refs_by_virtual_path.items()
            if not source_path_identity(virtual_path).is_absolute()
            and source_path_identity_key(source_ref.backend_address)
            in source_path_identities
        )

    @property
    def loadable_path(self) -> str:
        """Return the loadable virtual path bound to this lookup."""
        return self.lookup.full_virtual_path

    def explicit_metadata(self) -> SourceMetadataMapping | None:
        """Return metadata explicitly declared for this virtual path spelling."""
        metadata = self.projection.source_metadata_by_path.get(
            self.lookup.virtual_path
        )
        if metadata is None:
            return self.projection.source_metadata_by_path.get(
                self.lookup.full_virtual_path
            )
        return metadata

    def partition_axis_values(self) -> tuple[str, ...]:
        """Return active partition-axis values declared for this virtual path."""
        metadata = self.source_metadata()
        if metadata is None:
            return ()
        return source_component_metadata_values(
            metadata, AxisFamily.active().partition_axis()
        )

    def belongs_to_axis(self, axis_id: str) -> bool:
        """Return whether this virtual path belongs to ``axis_id``."""
        values = self.partition_axis_values()
        if not values:
            return True
        return any(
            source_metadata_values_equal(value, axis_id) for value in values
        )


@dataclass(frozen=True)
class VirtualWorkspaceSourceProjection:
    """Source-binding projection derived from OpenHCS virtual-workspace metadata."""

    source_refs_by_virtual_path: Mapping[str, SourcePixelRef]
    source_metadata_by_path: Mapping[str, SourceMetadataMapping]
    workspace_root: str | None = None
    source_projections_by_virtual_path: Mapping[str, SourceProjection] = field(
        default_factory=lambda: MappingProxyType({})
    )
    _pipeline_start_files_by_axis: dict[str | None, tuple[str, ...]] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    @classmethod
    def empty(
        cls, dataset_root: Path | None = None
    ) -> VirtualWorkspaceSourceProjection:
        workspace_root = None
        if dataset_root is not None:
            workspace_root = str(dataset_root)
        return cls(
            source_refs_by_virtual_path=MappingProxyType({}),
            source_metadata_by_path=MappingProxyType({}),
            source_projections_by_virtual_path=MappingProxyType({}),
            workspace_root=workspace_root,
        )

    @classmethod
    def from_workspace_metadata_if_available(
        cls,
        dataset_root: Path,
        metadata: WorkspaceMetadataPayload,
    ) -> VirtualWorkspaceSourceProjection | None:
        subdirectories = WorkspaceMetadataSubdirectories(metadata)
        if not subdirectories.has_workspace_mapping():
            return None
        builder = VirtualWorkspaceSourceProjectionBuilder(dataset_root)
        for subdirectory in subdirectories.values():
            builder.ingest_subdirectory(subdirectory)
        return builder.projection()

    @classmethod
    def from_accepted_subdirectories(
        cls,
        dataset_root: Path,
        accepted: Sequence[
            tuple[
                WorkspaceSubdirectoryPayload,
                VirtualWorkspaceSourceProjectionEntries,
            ]
        ],
        *,
        base_projection: VirtualWorkspaceSourceProjection | None = None,
    ) -> VirtualWorkspaceSourceProjection:
        """Build a projection from already-accepted subdirectories and optional base."""
        builder = VirtualWorkspaceSourceProjectionBuilder(dataset_root)
        if base_projection is not None:
            builder.ingest_projection(base_projection)
        for subdirectory, entries in accepted:
            builder.ingest_workspace_mapping(
                VirtualWorkspaceMapping.from_subdirectory(subdirectory)
            )
            builder.ingest_accepted_subdirectory(subdirectory, entries)
        return builder.projection()

    @classmethod
    def workspace_metadata_has_mapping(
        cls,
        metadata: WorkspaceMetadataPayload,
    ) -> bool:
        return WorkspaceMetadataSubdirectories(metadata).has_workspace_mapping()

    def for_lookup(
        self,
        lookup: VirtualWorkspacePathLookup,
    ) -> VirtualWorkspaceLookupView:
        """Bind one workspace path lookup to this projection."""
        return VirtualWorkspaceLookupView(self, lookup)

    def for_paths(
        self,
        virtual_path: str,
        full_virtual_path: str,
    ) -> VirtualWorkspaceLookupView:
        """Bind one virtual/full path pair to this projection."""
        return VirtualWorkspaceLookupView(
            self,
            VirtualWorkspacePathLookup.from_paths(virtual_path, full_virtual_path),
        )

    def for_virtual_path(self, virtual_path: str) -> VirtualWorkspaceLookupView:
        """Bind one relative virtual path and its loadable path to this projection."""
        loadable = (
            virtual_path
            if source_path_identity(virtual_path).is_absolute()
            or self.workspace_root is None
            else source_path_join(str(self.workspace_root), virtual_path)
        )
        return self.for_paths(virtual_path, loadable)

    @staticmethod
    def _has_distinct_source_aliases(
        source_aliases: tuple[str, ...],
        projection_count: int,
    ) -> bool:
        if len(source_aliases) != projection_count or len(source_aliases) <= 1:
            return False
        return len(set(source_aliases)) == len(source_aliases)

    def payload_composition_mode(
        self,
        lookups: tuple[VirtualWorkspacePathLookup, ...],
    ) -> type[RuntimePlaneAxis]:
        """Return the leading-axis topology declared by workspace projections."""
        projections = tuple(
            self.for_lookup(lookup).require_source_projection() for lookup in lookups
        )
        source_aliases = tuple(_item for projection in projections for _item in projection.for_projection_payload_composition_mode())
        if self._has_distinct_source_aliases(source_aliases, len(projections)):
            return SourceBindingPlaneAxis
        return RuntimeSlicePlaneAxis

    def all_pipeline_start_files(self) -> tuple[str, ...]:
        """Return all loadable virtual source paths across every runtime axis."""
        cached = self._pipeline_start_files_by_axis.get(None)
        if cached is not None:
            return cached

        result = tuple(
            dict.fromkeys(
                self.for_virtual_path(virtual_path).loadable_path
                for virtual_path in self.relative_virtual_paths()
            )
        )
        self._pipeline_start_files_by_axis[None] = result
        return result

    def pipeline_start_files(self, *, axis_id: str) -> tuple[str, ...]:
        """Return loadable virtual source paths for one runtime source axis."""
        cached = self._pipeline_start_files_by_axis.get(axis_id)
        if cached is not None:
            return cached

        result = tuple(
            dict.fromkeys(
                entry.loadable_path
                for virtual_path in self.relative_virtual_paths()
                for entry in (self.for_virtual_path(virtual_path),)
                if entry.belongs_to_axis(axis_id)
            )
        )
        self._pipeline_start_files_by_axis[axis_id] = result
        return result

    def files_for_projection_role(
        self,
        projection_role: type[SourceProjectionRole],
        *,
        axis_id: str,
    ) -> tuple[str, ...]:
        """Return source files belonging to one exact declared projection role."""

        return tuple(
            entry.loadable_path
            for virtual_path in self.relative_virtual_paths()
            for entry in (self.for_virtual_path(virtual_path),)
            if entry.belongs_to_axis(axis_id)
            and entry.require_source_projection().projection_role is projection_role
        )

    def source_occurrences_for_binding(
        self,
        binding: NamedSourceBinding,
        *,
        axis_id: str,
    ) -> tuple[tuple[str, SourceProjection], ...]:
        """Select exact declared occurrences without merging physical resources."""

        occurrences = []
        for path in self.files_for_projection_role(
            binding.projection_role, axis_id=axis_id
        ):
            projection = self.for_paths(path, path).require_source_projection()
            if projection.matches_binding(
                binding
            ) and projection.belongs_to_execution_axis(axis_id):
                occurrences.append((path, projection))
        return tuple(occurrences)

    def load_binding_payloads(
        self,
        paths: Sequence[str],
        *,
        binding: NamedSourceBinding,
        filemanager: FileManagerLike,
    ) -> tuple[RuntimeArrayData, ...]:
        """Load exact selected occurrences with their declared pixel semantics."""

        payloads = filemanager.load_batch(list(paths), Backend.VIRTUAL_WORKSPACE.value)
        if len(payloads) != len(paths):
            raise ValueError(
                f"Source-bound artifact {binding.input_spec().ref()!r} loaded "
                f"{len(payloads)} payloads for {len(paths)} workspace members."
            )
        projected_payloads = []
        for path, payload in zip(paths, payloads, strict=True):
            entry = self.for_paths(path, path)
            projection = entry.require_source_projection()
            if not projection.matches_binding(binding):
                raise ValueError(
                    f"Workspace projection for {path!r} does not match compiled "
                    f"source artifact {binding.input_spec().ref()!r}."
                )
            projected_payloads.append(apply_loaded_payload(binding, 
                entry.project_payload(payload),
                ImagePayloadSourceMetadataContext(
                    SourceImageIdentity(
                        entry.logical_path(), entry.source_metadata(),
                    ),
                    projection.ref.backend,
                    filemanager,
                    projection.ref.backend_address,
                ),
            ))
        return tuple(projected_payloads)

    def validate_runtime_metadata_projection(
        self,
        *,
        axis_id: str,
    ) -> None:
        """Fail if explicit source metadata cannot survive runtime path spelling."""

        failures: list[str] = []
        for virtual_path in self.relative_virtual_paths():
            entry = self.for_virtual_path(virtual_path)
            if not entry.belongs_to_axis(axis_id):
                continue
            loadable_path = entry.loadable_path
            expected_metadata = entry.explicit_metadata()
            if not expected_metadata:
                continue
            runtime_metadata = self.for_paths(
                loadable_path,
                loadable_path,
            ).source_metadata()
            if runtime_metadata is None:
                failures.append(f"{loadable_path}: missing source metadata")
                continue
            mismatched = tuple(
                key
                for key, expected_value in expected_metadata.items()
                if runtime_metadata.get(key) != expected_value
            )
            if mismatched:
                failures.append(
                    f"{loadable_path}: metadata mismatch for {mismatched!r}"
                )

        if failures:
            preview = "; ".join(failures[:10])
            if len(failures) > 10:
                preview = f"{preview}; ... ({len(failures)} paths total)"
            raise ValueError(
                "Source workspace projection cannot preserve explicit source "
                f"metadata for runtime load paths: {preview}."
            )

    def relative_virtual_paths(self) -> tuple[str, ...]:
        """Return canonical relative virtual paths for source projection traversal."""

        relative_virtual_paths = tuple(
            virtual_path
            for virtual_path in self.source_refs_by_virtual_path
            if not source_path_identity(virtual_path).is_absolute()
        )
        if relative_virtual_paths:
            return relative_virtual_paths
        return tuple(self.source_refs_by_virtual_path)

    def _derived_projection(
        self,
        source_refs: Mapping[str, SourcePixelRef],
        source_metadata: Mapping[str, SourceMetadataMapping],
        source_projections: Mapping[str, SourceProjection],
    ) -> VirtualWorkspaceSourceProjection:
        return VirtualWorkspaceSourceProjection(
            source_refs_by_virtual_path=MappingProxyType(dict(source_refs)),
            source_metadata_by_path=MappingProxyType(dict(source_metadata)),
            source_projections_by_virtual_path=MappingProxyType(
                dict(source_projections)
            ),
            workspace_root=self.workspace_root,
        )

    def component_values(self, component) -> tuple[str, ...]:
        """Derive the execution component domain from admitted source metadata."""
        return tuple(dict.fromkeys(
            value
            for path in self.relative_virtual_paths()
            for value in source_component_metadata_values(
                self.for_virtual_path(path).source_metadata() or {},
                component,
            )
        ))

    def filter_by_source_bindings(
        self,
        source_bindings: SourceBindingsDeclaration,
    ) -> VirtualWorkspaceSourceProjection:
        """Filter this prepared projection through declared source-binding filters."""
        if not source_bindings.source_filter_declarations:
            return self
        selected_paths: set[str] = set()
        selected_metadata_paths: set[str] = set()
        for path, ref in self.source_refs_by_virtual_path.items():
            metadata = self.for_paths(path, path).source_metadata()
            filter_paths = (
                ()
                if metadata is None
                else SourceMetadataFields.source_filter_paths(metadata)
            ) or (ref.backend_address, path)
            if source_bindings.source_path_filters_match(filter_paths):
                selected_paths.add(path)
                selected_metadata_paths.update((path, ref.backend_address))
        if not selected_paths:
            raise ValueError(
                "Declared source filters matched no prepared workspace sources."
            )
        return self._derived_projection(
            {
                path: ref
                for path, ref in self.source_refs_by_virtual_path.items()
                if path in selected_paths
            },
            {
                path: metadata
                for path, metadata in self.source_metadata_by_path.items()
                if path in selected_metadata_paths
            },
            {
                path: source
                for path, source in self.source_projections_by_virtual_path.items()
                if path in selected_paths
            },
        )

    def filtered_by_axis(
        self,
        *,
        axis_id: str,
    ) -> VirtualWorkspaceSourceProjection:
        """Return a projection view restricted to one multiprocessing axis."""
        return self.partition_by_axes((axis_id,))[axis_id]

    def partition_by_axes(
        self,
        axis_ids: Sequence[str],
    ) -> Mapping[str, VirtualWorkspaceSourceProjection]:
        """Admit all requested axis views in one traversal of this source epoch."""

        source_refs = {axis_id: {} for axis_id in axis_ids}
        source_metadata = {axis_id: {} for axis_id in source_refs}
        source_projections = {axis_id: {} for axis_id in source_refs}
        for virtual_path, source_ref in self.source_refs_by_virtual_path.items():
            entry = self.for_virtual_path(virtual_path)
            values = entry.partition_axis_values()
            selected_axes = (
                tuple(dict.fromkeys(value for value in values if value in source_refs))
                if values else tuple(source_refs)
            )
            if not selected_axes:
                continue
            projection = self.source_projections_by_virtual_path.get(virtual_path)
            metadata_records = tuple(
                (path, self.source_metadata_by_path[path])
                for path in (
                    virtual_path,
                    entry.loadable_path,
                    source_ref.backend_address,
                )
                if path in self.source_metadata_by_path
            )
            for axis_id in selected_axes:
                source_refs[axis_id][virtual_path] = source_ref
                if projection is not None:
                    source_projections[axis_id][virtual_path] = projection
                source_metadata[axis_id].update(metadata_records)

        return MappingProxyType({
            axis_id: self._derived_projection(
                refs,
                source_metadata[axis_id],
                source_projections[axis_id],
            )
            for axis_id, refs in source_refs.items()
        })

    def resolve_dataset_root(self, default_dataset_root: Path) -> Path:
        """Return this projection's workspace root when set, else ``default_dataset_root``."""
        return default_dataset_root if self.workspace_root is None else Path(self.workspace_root)

    def for_projection_relative_virtual_path(self, full_virtual_path: str) -> str:
        """Handle projection presence for _relative_virtual_path."""
        if self.workspace_root is None:
            return full_virtual_path
        try:
            return str(Path(full_virtual_path).relative_to(self.workspace_root))
        except ValueError:
            return full_virtual_path


@dataclass(frozen=True)
class VirtualWorkspaceImagePayloadProjection:
    """Join persisted semantics to loaded native headers for one workspace image."""

    source_metadata: SourceMetadataMapping | None = None
    source_alias: str | None = None
    persisted_metadata: ImagePayloadMetadata | None = None

    def metadata(self, loaded: ImagePayloadMetadata) -> ImagePayloadMetadata:
        """Preserve semantic omissions, but not an empty header's lost identity."""
        if self.persisted_metadata is None:
            return loaded
        metadata = self.persisted_metadata.with_source_spatial_context_from(
            loaded
        ).with_missing_intensity_from(loaded)
        provenance = metadata.source_provenance
        if not (
            provenance.source_identity.addressable
            or provenance.source_image_provenance_planes.has_values
        ):
            metadata = metadata.with_source_context_from(loaded)
        return metadata

    def apply(self, payload: RuntimeArrayData) -> RuntimeArrayData:
        """Apply declared component metadata and source aliases to one payload."""
        source_metadata = self.source_metadata
        if source_metadata is not None:
            source_metadata = SourceMetadataFields.with_fields(
                source_metadata, {}, without=(SOURCE_BINDING_ALIAS_METADATA_FIELD,)
            )
        payload = ImagePayload.of(payload)
        current_metadata = payload.metadata
        metadata = self.metadata(current_metadata)
        spatial_shape_yx = current_metadata.spatial_shape_yx(payload.data)
        resolved_spatial_domain = (
            metadata.source_spatial_domain.with_missing_from(
                current_metadata.source_spatial_domain
            )
            if spatial_shape_yx is None
            else metadata.source_spatial_domain.with_native_image_context(
                current_metadata.source_spatial_domain,
                image_shape_yx=spatial_shape_yx,
            )
        )
        metadata = metadata.replace_fields(
            source_spatial_domain=resolved_spatial_domain
        )
        if source_metadata is not None and self.persisted_metadata is None:
            metadata = metadata.with_source_component_metadata(source_metadata)
        if self.source_alias is not None:
            metadata = metadata.with_source_provenance(
                metadata.source_provenance.with_source_image_names((self.source_alias,))
            )
        return metadata.payload_with(
            payload.data,
            payload.mask,
        )


@lru_cache(maxsize=8192)
def source_schema_filename_metadata(path: str) -> SourceMetadataMapping | None:
    """Return component metadata encoded in a normalized virtual source filename."""


    parsed = SourceSchemaFilenameParser().parse_filename(path)
    if parsed is None:
        return None
    return parsed.wire_mapping()


@dataclass(slots=True)
class VirtualWorkspaceSourceProjectionBuilder:
    """Build source-binding projection data from OpenHCS virtual-workspace metadata."""

    dataset_root: Path
    workspace_source_refs: dict[str, SourcePixelRef] = field(default_factory=dict)
    source_metadata_by_path: dict[str, SourceMetadataMapping] = field(
        default_factory=dict
    )
    source_projections_by_virtual_path: dict[str, SourceProjection] = field(
        default_factory=dict
    )

    def ingest_projection(
        self,
        projection: VirtualWorkspaceSourceProjection,
    ) -> None:
        """Seed this builder from an existing immutable workspace projection."""
        self.ingest_workspace_mapping(
            VirtualWorkspaceMapping(projection.source_refs_by_virtual_path)
        )
        self.ingest_source_projections(
            VirtualWorkspaceSourceProjectionEntries(
                projection.source_projections_by_virtual_path
            )
        )
        self.ingest_source_metadata(
            VirtualWorkspaceSourceMetadataEntries(projection.source_metadata_by_path)
        )

    def ingest_subdirectory(self, subdirectory: WorkspaceSubdirectoryPayload) -> None:
        workspace_mapping = VirtualWorkspaceMapping.from_subdirectory(subdirectory)
        self.ingest_workspace_mapping(workspace_mapping)
        self.ingest_accepted_subdirectory(
            subdirectory,
            VirtualWorkspaceSourceProjectionEntries.from_subdirectory(subdirectory),
        )

    def ingest_workspace_mapping(
        self, workspace_mapping: VirtualWorkspaceMapping
    ) -> None:
        for virtual_path, source_ref in workspace_mapping.entries.items():
            self.record_workspace_source_path(virtual_path, source_ref)

    def record_workspace_source_path(
        self,
        virtual_path: str,
        source_ref: SourcePixelRef,
    ) -> None:
        require_source_pixel_ref(
            source_ref,
            "Workspace source references must be SourcePixelRef values.",
        )
        loadable_path = str(self.dataset_root / virtual_path)
        self.workspace_source_refs[virtual_path] = source_ref
        self.workspace_source_refs[loadable_path] = source_ref

    def ingest_accepted_subdirectory(
        self,
        subdirectory: WorkspaceSubdirectoryPayload,
        source_projections: VirtualWorkspaceSourceProjectionEntries,
    ) -> None:
        """Ingest admitted projections, then their correlated source fields.

        Workspace mappings must already be ingested. Raw readers admit each
        projection after its mapping; reconciliation admits the whole document's
        projection records before any workspace fields. Both share this tail.
        """
        self.ingest_source_projections(source_projections)
        self.ingest_source_metadata(
            VirtualWorkspaceSourceMetadataEntries.from_subdirectory(subdirectory)
        )

    def ingest_source_projections(
        self,
        source_projections: VirtualWorkspaceSourceProjectionEntries,
    ) -> None:
        """Ingest a projection-only source authority after its workspace mapping."""
        for virtual_path, projection in source_projections.entries.items():
            mapped_ref = self.workspace_source_refs.get(virtual_path)
            if mapped_ref is None:
                raise RuntimeError(
                    "source_projection has no workspace_mapping entry for "
                    f"{virtual_path!r}."
                )
            if projection.ref != mapped_ref:
                raise RuntimeError(
                    "source_projection ref conflicts with workspace_mapping for "
                    f"{virtual_path!r}."
                )
            self.source_projections_by_virtual_path[virtual_path] = projection
            self.source_projections_by_virtual_path[
                str(self.dataset_root / virtual_path)
            ] = projection

    def ingest_source_metadata(
        self,
        source_metadata: VirtualWorkspaceSourceMetadataEntries,
    ) -> None:
        for virtual_path, metadata_fields in source_metadata.entries.items():
            self.record_source_metadata(virtual_path, metadata_fields)

    def record_source_metadata(
        self,
        virtual_path: str,
        metadata_fields: SourceMetadataMapping,
    ) -> None:
        normalized_metadata = SourceMetadataFields.readonly_snapshot(metadata_fields)
        self.source_metadata_by_path[virtual_path] = normalized_metadata
        self.source_metadata_by_path[str(self.dataset_root / virtual_path)] = (
            normalized_metadata
        )

    def projection(self) -> VirtualWorkspaceSourceProjection:
        if not self.workspace_source_refs:
            raise RuntimeError(
                "virtual_workspace source binding resolution requires "
                "workspace_mapping entries in workspace metadata."
            )
        return VirtualWorkspaceSourceProjection(
            source_refs_by_virtual_path=MappingProxyType(self.workspace_source_refs),
            source_metadata_by_path=MappingProxyType(self.source_metadata_by_path),
            source_projections_by_virtual_path=MappingProxyType(
                self.source_projections_by_virtual_path
            ),
            workspace_root=str(self.dataset_root),
        )
