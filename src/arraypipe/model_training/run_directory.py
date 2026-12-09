"""The model-training axis family and its dataset: one model's run directory.

One dataset is one model being trained: its run directory holds the model's
inputs, the outputs each training stage writes, and the completion records that
let a rerun skip finished stages. A session batch over several run directories
trains several models.
"""

from __future__ import annotations

from pathlib import Path

from arraypipe.axes.axis_declarations import Axis, AxisFamily, LabelValued, PartitionAxis
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.metadata_component_values import MetadataComponentValueSet
from arraypipe.dataset_sources.source import DiskOnlyDatasetSource, SourceSelectionRole


class ModelTraining(AxisFamily):
    """Training runs: no spatial payload, one lane per model."""

    payload_spatial_rank = 0

    class Model(Axis, PartitionAxis, LabelValued):
        """The model a run directory trains, labelled by the directory's name."""

        name = "model"


class ModelRunRole(SourceSelectionRole):
    """A run directory is selected explicitly; it carries no format to detect."""

    role_name = "model_run"

    @classmethod
    def should_create_local_metadata(cls) -> bool:
        return False


class ModelRunMetadata(MetadataHandler):
    """A run directory's metadata: its components, with no image facts."""

    def find_metadata_file(self, dataset_root):
        return Path(dataset_root) / "model_run.json"

    def component_value_set(self, dataset_root):
        return MetadataComponentValueSet.from_partial(())


class ModelRunSource(ModelRunRole, DiskOnlyDatasetSource):
    """One model's run directory, read and written in place on disk."""

    source_name = "model_run"
    metadata_handler_class = ModelRunMetadata

    @property
    def root_dir(self) -> str:
        return "."

    @classmethod
    def create(cls, *, filemanager, pattern_format=None, source_bindings_config=None):
        del filemanager, pattern_format, source_bindings_config
        return cls(None, ModelRunMetadata())

    def initialize_workspace(self, dataset_root, filemanager):
        del filemanager
        return Path(dataset_root)

    def axis_values(self, input_dir, filemanager, axes):
        del filemanager
        return {
            axis: ([Path(input_dir).name] if axis is ModelTraining.Model else [])
            for axis in axes
        }
