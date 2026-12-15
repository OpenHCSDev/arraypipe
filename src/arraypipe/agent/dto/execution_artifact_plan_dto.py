from __future__ import annotations

from dataclasses import dataclass, field

from arraypipe.agent.dto.common import NamedKindFields
from arraypipe.artifacts.plans import SourceStepReferenceMixin
from arraypipe.array_callable.function_patterns import StepIndexStepNameMixin
from arraypipe.array_pipeline.step_plan_components import DatasetSubDirBackendMixin
from arraypipe.dataset_sources.workspace_path_lookup import VirtualPathFieldsMixin
from arraypipe.array_steps.function_artifact_materialization_preview import ArtifactMaterializationPathFields
from python_introspect import JsonObject

from formbridge.contracts import AgentResultEnvelope


@dataclass(frozen=True, kw_only=True)
class DatasetAxisFilterFields:
    """Shared dataset path and optional axis filter for artifact-plan inspection DTOs."""

    __slots__ = ()

    dataset_path: str
    axis_filter: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PipelineSourceArtifactPlanInspectionRequest(DatasetAxisFilterFields):
    """Compile pycodified pipeline source and inspect bounded artifact planning."""

    pipeline_source: str
    global_config_id: str | None = None

    @classmethod
    def from_fields(
        cls,
        *,
        dataset_path: str,
        pipeline_source: str,
        axis_filter: list[str] | None = None,
        global_config_id: str | None = None,
    ) -> PipelineSourceArtifactPlanInspectionRequest:
        return cls(
            dataset_path=dataset_path,
            pipeline_source=pipeline_source,
            axis_filter=tuple(axis_filter or ()),
            global_config_id=global_config_id,
        )


@dataclass(frozen=True, slots=True)
class ArtifactMaterializationPathSummary(ArtifactMaterializationPathFields):
    candidate_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ArtifactMaterializationPlanSummary:
    persistent_enabled: bool
    persistent_backend: str | None = None
    analysis_output_dir: str | None = None
    paths: tuple[ArtifactMaterializationPathSummary, ...] = ()
    runtime_resolved: bool = False
    disabled: bool = False
    filename_uses_source_identity: bool = False
    runtime_metadata_can_refine_paths: bool = False
    note: str | None = None


@dataclass(frozen=True, slots=True)
class ArtifactStoragePlanSummary(NamedKindFields):
    path: str
    group_keys: tuple[str | None, ...] = ()
    paths_by_group: tuple[JsonObject, ...] = ()


@dataclass(frozen=True, slots=True)
class ArtifactInputPlanSummary(SourceStepReferenceMixin, ArtifactStoragePlanSummary):
    """Summary of one consumed artifact plan."""


@dataclass(frozen=True, slots=True)
class ArtifactPlanSummary(ArtifactStoragePlanSummary):
    materialization: ArtifactMaterializationPlanSummary | None = None


@dataclass(frozen=True, kw_only=True)
class MainFlowMaterializationPlanSummary(DatasetSubDirBackendMixin):
    """Compiled persistent checkpoint for a step's ordinary main-flow result."""

    output_dir: str
    analysis_results_dir: str | None = None


@dataclass(frozen=True, slots=True)
class ViewerStreamingPlanSummary:
    """One enabled, compile-resolved viewer config attached to a step plan."""

    config_key: str
    viewer_type: str
    backend: str
    effective_config: JsonObject = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompiledStepPlanSummary(StepIndexStepNameMixin):
    output_dir: str | None
    main_flow_axis_persistence_enabled: bool | None = None
    execution_groups: tuple[str | None, ...] = ()
    main_flow_materialization: MainFlowMaterializationPlanSummary | None = None
    viewer_streaming: tuple[ViewerStreamingPlanSummary, ...] = ()
    artifact_inputs: tuple[ArtifactInputPlanSummary, ...] = ()
    artifact_outputs: tuple[ArtifactPlanSummary, ...] = ()
    truncated_artifact_input_count: int = 0
    truncated_artifact_output_count: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceWorkspaceFileRecord(VirtualPathFieldsMixin):
    """One source item exposed through the compiled virtual workspace."""

    source_path: str | None = None
    source_metadata: JsonObject = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SourceWorkspaceSummary:
    """Counts source-bound virtual files, not the dataset's total inventory.

    Zero files means no source-bound virtual mappings were compiled. Native
    dataset input may still be available through the application's source handler.
    """

    file_count: int = 0
    files: tuple[SourceWorkspaceFileRecord, ...] = ()
    truncated_file_count: int = 0
    axis_file_counts: JsonObject = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class ArtifactPlanInspection(DatasetAxisFilterFields, AgentResultEnvelope):
    axis_count: int = 0
    axes: tuple[str, ...] = ()
    truncated_axis_count: int = 0
    step_count: int = 0
    steps: tuple[CompiledStepPlanSummary, ...] = ()
    truncated_step_count: int = 0
    worker_assignments: JsonObject = field(default_factory=dict)
    source_workspace: SourceWorkspaceSummary = field(
        default_factory=SourceWorkspaceSummary
    )
    progress_event_count: int = 0
