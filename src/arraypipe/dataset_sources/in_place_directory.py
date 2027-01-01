"""In-place workspace directories as domain-agnostic ArrayPipe dataset sources.

An in-place directory source needs no image dimensions or virtual-workspace
relocation; it is initialized in place on disk, and a campaign over several
directories partitions across them.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

from polystore.filemanager import FileManager

from arraypipe.axes.axis_declarations import Axis
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.metadata_component_values import MetadataComponentValueSet
from arraypipe.dataset_sources.source import (
    DatasetSource,
    DiskOnlyDatasetSource,
    NoLocalMetadataSourceRole,
)
from arraypipe.dataset_sources.source_bindings_config import SourceBindingsConfig


class InPlaceDirectoryMetadata(MetadataHandler):
    """Metadata handler for an in-place workspace directory with zero image plane facts."""

    metadata_filename: ClassVar[str] = "workspace_metadata.json"

    def find_metadata_file(self) -> Path:
        return Path(self.dataset_root) / self.metadata_filename

    def component_value_set(self) -> MetadataComponentValueSet:
        return MetadataComponentValueSet.from_partial(())


class InPlaceDirectorySource(NoLocalMetadataSourceRole, DiskOnlyDatasetSource):
    """Shared base for disk-backed directory workspaces read and written in place."""

    metadata_handler_class: ClassVar[type[MetadataHandler]] = InPlaceDirectoryMetadata

    @property
    def root_dir(self) -> str:
        return "."

    @classmethod
    def create(
        cls,
        *,
        filemanager: FileManager,
        pattern_format: str | None = None,
        source_bindings_config: SourceBindingsConfig | None = None,
    ) -> DatasetSource:
        del filemanager, pattern_format, source_bindings_config
        return cls(None, cls.metadata_handler_class())

    def initialize_workspace(self, dataset_root: Path, filemanager: FileManager) -> Path:
        del filemanager
        return Path(dataset_root)

    @abstractmethod
    def axis_values(
        self,
        input_dir: str | Path,
        filemanager: FileManager,
        axes: Iterable[type[Axis]],
    ) -> dict[type[Axis], list[str]]:
        """Return discovered axis value lists for ``input_dir``."""


__all__ = [
    "InPlaceDirectoryMetadata",
    "InPlaceDirectorySource",
]
