"""Unit tests for L1_KERNEL DatasetStage, DatasetStageModule, and InPlaceDirectorySource."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
import sys

from polystore.filemanager import FileManager

from arraypipe.axes.axis_declarations import Axis
from arraypipe.callable.completion_reuse import RecomputeEveryRun, ReuseRecordedCompletion
from arraypipe.callable.dataset_stage import (
    DatasetStage,
    DatasetStageModule,
    LiveDatasetStage,
)
from arraypipe.dataset_sources.in_place_directory import (
    InPlaceDirectoryMetadata,
    InPlaceDirectorySource,
)
from arraypipe.mcp.kernel_smoke_app import ArrayPipeSmokeAxisFamily


class _SampleWorkspaceMetadata(InPlaceDirectoryMetadata):
    metadata_filename = "sample_workspace.json"


class _SampleWorkspaceSource(InPlaceDirectorySource):
    role_name = "sample_workspace"
    source_name = "sample_workspace"
    metadata_handler_class = _SampleWorkspaceMetadata
    default_for_axis_family = ArrayPipeSmokeAxisFamily

    def axis_values(
        self,
        input_dir: str | Path,
        filemanager: FileManager,
        axes: Iterable[type[Axis]],
    ) -> dict[type[Axis], list[str]]:
        del filemanager
        label = Path(input_dir).name
        return {axis: list(axis.single_directory_axis_values(label)) for axis in axes}


class _BaseStage(DatasetStage):
    inputs = ("seed_manifest",)


class _RefineWorkspace(_BaseStage):
    outputs = ("refined_receipt",)

    def run(self, context: object, *, iterations: int = 4, **_inputs: object) -> tuple[object, int]:
        return (context, iterations)


class _StreamLiveWorkspace(LiveDatasetStage, _BaseStage):
    inputs = ("refined_receipt",)
    outputs = ("stream_manifest",)

    def run(self, context: object, **_inputs: object) -> object:
        return context


def test_dataset_stage_mro_composition_and_catalog_adoption() -> None:
    assert _RefineWorkspace.step_inputs() == ("seed_manifest",)
    assert _RefineWorkspace.step_outputs() == ("refined_receipt",)
    assert _RefineWorkspace.step_name() == "_refine_workspace"
    assert isinstance(_RefineWorkspace.reuse, ReuseRecordedCompletion)

    assert _StreamLiveWorkspace.step_inputs() == ("seed_manifest", "refined_receipt")
    assert _StreamLiveWorkspace.step_outputs() == ("stream_manifest",)
    assert isinstance(_StreamLiveWorkspace.reuse, RecomputeEveryRun)

    mod_name = "_synthetic_dataset_stage_catalog"
    mod = ModuleType(mod_name)
    sys.modules[mod_name] = mod
    try:
        class BuildPocket(DatasetStage):
            outputs = ("pocket_manifest",)

            def run(self, context: object, **_inputs: object) -> object:
                return context

        BuildPocket.__module__ = mod_name
        vars(mod)["BuildPocket"] = BuildPocket
        DatasetStageModule.adopt(mod_name)
        assert isinstance(mod, DatasetStageModule)
        assert mod.catalog_functions() == (BuildPocket.step,)
        assert mod.__getattr__("build_pocket") is BuildPocket.step
    finally:
        sys.modules.pop(mod_name, None)


def test_in_place_directory_source_metadata_and_axis_values(tmp_path: Path) -> None:
    ws = tmp_path / "complex_3k99"
    ws.mkdir()
    fm = FileManager({})
    source = _SampleWorkspaceSource.create(filemanager=fm)
    assert isinstance(source, _SampleWorkspaceSource)
    assert source.root_dir == "."
    assert source.initialize_workspace(ws, fm) == ws
    values = source.axis_values(ws, fm, (ArrayPipeSmokeAxisFamily.SmokeLane,))
    assert values[ArrayPipeSmokeAxisFamily.SmokeLane] == ["complex_3k99"]

    meta = _SampleWorkspaceMetadata()
    meta.dataset_root = ws
    assert meta.find_metadata_file() == ws / "sample_workspace.json"
