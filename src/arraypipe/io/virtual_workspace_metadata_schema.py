from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Generic, Self, TypeAlias, TypeVar

from arraypipe.application import Application
from arraypipe.axes.axis_declarations import AxisFamily, ColourAxis
from arraypipe.source.source_projection_set import SourceProjectionMetadataSerializer
from polystore.metadata_writer import MetadataConfig
from polystore.virtual_workspace import SourcePixelRef

_EntryT = TypeVar("_EntryT")


@cache
def workspace_metadata_config() -> MetadataConfig:
    """The workspace metadata file contract; the file is named for the active application."""

    return MetadataConfig(METADATA_FILENAME=f"{Application.active().name}_metadata.json")


class MetadataWriteError(Exception):
    """Raised when a workspace metadata transaction fails."""


def get_metadata_path(dataset_root: str | Path) -> Path:
    """Return the metadata path for one dataset root."""

    return workspace_metadata_config().metadata_path(dataset_root)


@dataclass(frozen=True)
class WorkspaceMetadataFields:
    """Field identities declared by the workspace metadata contract.

    Shared keys derive from the source-projection serializer declarations so
    the persisted contract has exactly one spelling per field.
    """

    SUBDIRECTORIES: str = MetadataConfig.SUBDIRECTORIES_KEY
    IMAGE_FILES: str = SourceProjectionMetadataSerializer.IMAGE_FILES_FIELD
    AVAILABLE_BACKENDS: str = (
        SourceProjectionMetadataSerializer.AVAILABLE_BACKENDS_FIELD
    )
    SOURCE_METADATA: str = SourceProjectionMetadataSerializer.SOURCE_METADATA_FIELD
    SOURCE_PROJECTION: str = SourceProjectionMetadataSerializer.SOURCE_PROJECTION_FIELD
    SOURCE_DIAGNOSTICS: str = (
        SourceProjectionMetadataSerializer.SOURCE_DIAGNOSTICS_FIELD
    )
    SOURCE_BINDINGS_DECLARATION_IDENTITY: str = "source_bindings_declaration_identity"
    WORKSPACE_MAPPING: str = SourceProjectionMetadataSerializer.WORKSPACE_MAPPING_FIELD
    GRID_DIMENSIONS: str = SourceProjectionMetadataSerializer.GRID_DIMENSIONS_FIELD
    PIXEL_SIZE: str = SourceProjectionMetadataSerializer.PIXEL_SIZE_FIELD
    SOURCE_FILENAME_PARSER_NAME: str = (
        SourceProjectionMetadataSerializer.SOURCE_FILENAME_PARSER_NAME_FIELD
    )
    SOURCE_HANDLER_NAME: str = (
        SourceProjectionMetadataSerializer.SOURCE_HANDLER_NAME_FIELD
    )
    # Per-axis collection fields derive from axis.metadata_collection_field.
    # Collection fields owned by no axis; readers consume them from persisted datasets.
    OBJECTIVES: str = "objectives"
    DEFAULT_SUBDIRECTORY: str = "."


FIELDS = WorkspaceMetadataFields()


JsonScalar: TypeAlias = str | int | float | bool | None


JsonValue: TypeAlias = JsonScalar | Mapping[str, "JsonValue"] | Sequence["JsonValue"]


WorkspaceMetadataPayload: TypeAlias = Mapping[str, JsonValue]


WorkspaceSubdirectoryPayload: TypeAlias = Mapping[str, JsonValue]


@dataclass(frozen=True)
class WorkspaceMetadataSubdirectories:
    """Typed view over workspace metadata subdirectory payloads."""

    metadata: WorkspaceMetadataPayload

    @classmethod
    def from_path(cls, path: Path) -> WorkspaceMetadataSubdirectories:
        """Load the durable projection document for completed-dataset reconciliation."""
        if not path.is_file():
            return cls({})
        with path.open(encoding="utf-8") as stream:
            return cls(json.load(stream))

    def items(self) -> tuple[tuple[str, WorkspaceSubdirectoryPayload], ...]:
        subdirectories = self.metadata.get(FIELDS.SUBDIRECTORIES)
        if subdirectories is None:
            return ()
        if not isinstance(subdirectories, Mapping):
            raise RuntimeError("Workspace metadata subdirectories must be a mapping.")
        items: list[tuple[str, WorkspaceSubdirectoryPayload]] = []
        for name, subdirectory in subdirectories.items():
            if not isinstance(subdirectory, Mapping):
                raise RuntimeError(
                    f"Workspace metadata subdirectory {name!r} must be a mapping."
                )
            items.append((str(name), subdirectory))
        return tuple(items)

    def values(self) -> tuple[WorkspaceSubdirectoryPayload, ...]:
        return tuple(subdirectory for _, subdirectory in self.items())

    def has_workspace_mapping(self) -> bool:
        return any(
            VirtualWorkspaceMapping.from_subdirectory(subdirectory).has_entries
            for subdirectory in self.values()
        )


@dataclass(frozen=True)
class VirtualWorkspaceSubdirectorySection(ABC, Generic[_EntryT]):
    """Validated immutable key-value section decoded from a workspace subdirectory."""

    entries: Mapping[str, _EntryT]

    @classmethod
    def empty(cls) -> Self:
        return cls(MappingProxyType({}))

    @property
    def has_entries(self) -> bool:
        return bool(self.entries)

    @classmethod
    @abstractmethod
    def from_subdirectory(
        cls,
        subdirectory: WorkspaceSubdirectoryPayload,
    ) -> Self:
        """Decode this section from one virtual-workspace subdirectory payload."""


@dataclass(frozen=True)
class VirtualWorkspaceMappingSection(VirtualWorkspaceSubdirectorySection[_EntryT]):
    """Subdirectory section whose payload is a single string-keyed mapping field."""

    section_field: ClassVar[str]
    section_error_message: ClassVar[str]

    @classmethod
    @abstractmethod
    def _decode_entry(cls, value: JsonValue) -> _EntryT:
        """Decode one raw mapping value into this section's typed entry."""

    @classmethod
    def from_subdirectory(
        cls,
        subdirectory: WorkspaceSubdirectoryPayload,
    ) -> Self:
        raw_mapping = subdirectory.get(cls.section_field)
        if raw_mapping is None:
            return cls.empty()
        if not isinstance(raw_mapping, Mapping):
            raise RuntimeError(cls.section_error_message)
        return cls(
            MappingProxyType(
                {
                    str(key): cls._decode_entry(value)
                    for key, value in raw_mapping.items()
                }
            )
        )


@dataclass(frozen=True)
class VirtualWorkspaceMapping(VirtualWorkspaceMappingSection[SourcePixelRef]):
    """Validated virtual-workspace mapping entries for one subdirectory."""

    section_field: ClassVar[str] = FIELDS.WORKSPACE_MAPPING
    section_error_message: ClassVar[str] = (
        "virtual_workspace workspace_mapping must be a mapping."
    )

    @classmethod
    def _decode_entry(cls, value: JsonValue) -> SourcePixelRef:
        return SourcePixelRef.from_workspace_mapping(value)

    def require_source_ref(self, virtual_path: str) -> SourcePixelRef:
        source_ref = self.entries.get(virtual_path)
        if source_ref is None:
            raise ValueError(
                "Workspace metadata is missing a source mapping for "
                f"{virtual_path!r}."
            )
        return source_ref


@dataclass(frozen=True)
class VirtualWorkspaceChannelLabels(VirtualWorkspaceSubdirectorySection[str]):
    """Validated colour-axis labels for one virtual-workspace subdirectory."""

    @classmethod
    def from_subdirectory(
        cls,
        subdirectory: WorkspaceSubdirectoryPayload,
    ) -> VirtualWorkspaceChannelLabels:
        entries: dict[str, str] = {}
        for colour_axis in AxisFamily.active().with_role(ColourAxis):
            labels = subdirectory.get(colour_axis.metadata_collection_field)
            if labels is None:
                continue
            if not isinstance(labels, Mapping):
                raise RuntimeError(
                    f"virtual_workspace {colour_axis.name} labels must be a mapping."
                )
            entries.update({str(key): str(value) for key, value in labels.items()})
        return cls(MappingProxyType(entries))


