"""In-place run/workspace directories as ArrayPipe dataset sources.

An in-place directory source needs no image dimensions or virtual-workspace
relocation; it is initialized in place on disk, and a campaign over several
directories partitions across them.
"""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path
from typing import ClassVar

from arraypipe.axes.axis_declarations import Axis, AxisFamily, LabelValued, PartitionAxis
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.metadata_component_values import MetadataComponentValueSet
from arraypipe.dataset_sources.source import DiskOnlyDatasetSource, NoLocalMetadataSourceRole


class ModelTraining(AxisFamily):
    """Training runs: no spatial payload, one lane per model."""

    payload_spatial_rank = 0

    class Model(PartitionAxis, Axis, LabelValued):
        """The model a run directory trains, labelled by the directory's name."""

        name = "model"


class ModelRunMetadata(MetadataHandler):
    """An in-place workspace directory's metadata: its components, with no image facts."""

    def find_metadata_file(self) -> Path:
        return Path(self.dataset_root) / "model_run.json"

    def component_value_set(self) -> MetadataComponentValueSet:
        return MetadataComponentValueSet.from_partial(())


class InPlaceDirectorySource(NoLocalMetadataSourceRole, DiskOnlyDatasetSource):
    """Shared base for disk-backed directory workspaces read and written in place."""

    metadata_handler_class: ClassVar[type[MetadataHandler]] = ModelRunMetadata

    @property
    def root_dir(self) -> str:
        return "."

    @classmethod
    def create(cls, *, filemanager, pattern_format=None, source_bindings_config=None):
        del filemanager, pattern_format, source_bindings_config
        return cls(None, cls.metadata_handler_class())

    def initialize_workspace(self, dataset_root, filemanager) -> Path:
        del filemanager
        return Path(dataset_root)

    @abstractmethod
    def axis_values(self, input_dir, filemanager, axes):
        """Return discovered axis value tuples for ``input_dir``."""


class ModelRunSource(InPlaceDirectorySource):
    """One model's run directory, read and written in place on disk."""

    role_name = "model_run"
    source_name = "model_run"
    metadata_handler_class = ModelRunMetadata
    default_for_axis_family = ModelTraining

    def axis_values(self, input_dir, filemanager, axes):
        del filemanager
        run_name = Path(input_dir).name
        return {
            axis: axis.single_directory_axis_values(run_name)
            for axis in axes
        }
