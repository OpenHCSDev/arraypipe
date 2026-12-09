"""The run axis family and the run-directory dataset source."""

from __future__ import annotations

from pathlib import Path

from arraypipe.axes.axis_declarations import Axis, AxisFamily, LabelValued, PartitionAxis
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.metadata_component_values import MetadataComponentValueSet
from arraypipe.dataset_sources.source import DiskOnlyDatasetSource, SourceSelectionRole


class Run(AxisFamily):
    payload_spatial_rank = 0

    class Lane(Axis, PartitionAxis, LabelValued):
        name = "run"


class RunDirectoryRole(SourceSelectionRole):
    role_name = "run_directory"

    @classmethod
    def should_create_local_metadata(cls) -> bool:
        return False


class RunDirectoryMetadata(MetadataHandler):
    def find_metadata_file(self, dataset_root):
        return Path(dataset_root) / "no-image-metadata"

    def get_grid_dimensions(self, dataset_root):
        raise NotImplementedError("a run directory has no grid")

    def get_pixel_size(self, dataset_root):
        raise NotImplementedError("a run directory has no pixels")

    def component_value_set(self, dataset_root):
        return MetadataComponentValueSet.from_partial(())

    def get_image_files(self, dataset_root, all_subdirs=False):
        return []


class RunDirectorySource(RunDirectoryRole, DiskOnlyDatasetSource):
    source_name = "run_directory"
    metadata_handler_class = RunDirectoryMetadata

    @property
    def root_dir(self) -> str:
        return "."

    @classmethod
    def create(cls, *, filemanager, pattern_format=None, source_bindings_config=None):
        del pattern_format, source_bindings_config
        del filemanager
        return cls(None, RunDirectoryMetadata())

    def initialize_workspace(self, dataset_root, filemanager):
        del filemanager
        return Path(dataset_root)

    def axis_values(self, input_dir, filemanager, axes):
        del input_dir, filemanager
        return {axis: (["run"] if axis is Run.Lane else []) for axis in axes}
