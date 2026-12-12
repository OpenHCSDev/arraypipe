"""Application-neutral callable catalog contract summaries."""

from __future__ import annotations

from collections.abc import Callable

from arraypipe.agent.dto.function_parameter_dto import (
    FunctionArtifactSpec,
    FunctionRuntimeContractSummary,
)
from arraypipe.artifacts.payload_kinds import (
    MeasurementsArtifactType,
    RelationshipsArtifactType,
)
from arraypipe.artifacts.specs import ArtifactSpec
from arraypipe.callable.callable_contract import CallableContract
from arraypipe.callable.unified_registry import FunctionMetadata

MAX_FUNCTION_DETAIL_DOC_CHARS = 50000


def noop_status_callback(_message: str) -> None:
    """Default status callback when no caller progress listener is attached."""


def import_path(module: str, name: str) -> str:
    return f"{module}.{name}" if module else name


def metadata_display_name(function_id: str, metadata: FunctionMetadata) -> str:
    return metadata.display_name or function_id.rsplit(":", 1)[-1]


def metadata_module(metadata: FunctionMetadata) -> str:
    return metadata.module or metadata.func.__module__


def import_path_candidates(
    function_id: str, metadata: FunctionMetadata
) -> frozenset[str]:
    func = metadata.func
    module = metadata_module(metadata)
    return frozenset(
        candidate
        for candidate in (
            import_path(module, metadata_display_name(function_id, metadata)),
            import_path(func.__module__, func.__name__),
            import_path(func.__module__, func.__qualname__),
            import_path(module, func.__name__),
            import_path(module, func.__qualname__),
        )
        if candidate
    )


def runtime_contract_summary(
    func: Callable, contract: CallableContract | None = None
) -> FunctionRuntimeContractSummary:
    """Project the application-neutral runtime contract for one callable."""

    callable_contract = contract or CallableContract.from_callable(func)
    return FunctionRuntimeContractSummary(
        callable_kind="regular",
        processing_contract=callable_contract.for_contract_runtime_contract_summary(),
        runtime_bound_parameters=callable_contract.runtime_bound_parameter_names,
        required_axis_roles=tuple(
            role.__name__ for role in callable_contract.required_axis_roles
        ),
        artifact_inputs=artifact_specs(callable_contract.artifact_inputs),
        artifact_outputs=artifact_specs(callable_contract.artifact_outputs),
        cellprofiler_module=None,
        source_binding_rule=source_binding_rule(callable_contract),
        materialization_rule=materialization_rule(callable_contract),
        measurement_rule=measurement_rule(callable_contract),
        pattern_compatibility_rule=pattern_compatibility_rule(),
    )


def artifact_specs(specs) -> tuple[FunctionArtifactSpec, ...]:
    return tuple(artifact_spec(spec) for spec in specs)


def artifact_spec(spec: ArtifactSpec) -> FunctionArtifactSpec:
    viewer_streaming = spec.viewer_streaming.name
    if viewer_streaming is None:
        raise TypeError("ViewerStreaming declarations require a registered name.")
    return FunctionArtifactSpec(
        name=spec.name,
        kind=spec.artifact_type.value,
        required=spec.required,
        sidecar_role=spec.for_spec_artifact_spec(),
        materialization_uses_source_identity_filename=(
            spec.materialization_uses_source_identity_filename()
        ),
        viewer_streaming=viewer_streaming,
    )


def source_binding_rule(contract: CallableContract) -> str | None:
    if contract.artifact_inputs:
        return (
            "Artifact input bindings are resolved from canonical CallableContract "
            "artifact_inputs during compilation."
        )
    return None


def materialization_rule(contract: CallableContract) -> str | None:
    if contract.artifact_outputs:
        return (
            "Artifact output materialization is derived from output artifact kinds "
            "and compile/runtime materialization policy."
        )
    return None


def measurement_rule(contract: CallableContract) -> str | None:
    measurement_kinds = {MeasurementsArtifactType, RelationshipsArtifactType}
    if any(
        spec.artifact_type in measurement_kinds
        for spec in (*contract.artifact_inputs, *contract.artifact_outputs)
    ):
        return (
            "Measurement and relationship rows are projected by the selected runtime "
            "plan and materialized as declared artifacts."
        )
    return None


def pattern_compatibility_rule() -> str:
    return (
        "Regular callables may participate in standard FunctionStep callable, tuple, "
        "list, or dict patterns subject to compiler validation. Dictionary keys are "
        "normalized group identities selected by group_by, may intentionally cover "
        "only a subset of available component values, and omit groups that should not "
        "be invoked; compilation rejects keys absent from the available component domain."
    )


def bounded_detail_doc(doc: str, *, max_doc_chars: int) -> tuple[str, bool, int]:
    effective_max_doc_chars = max(0, min(max_doc_chars, MAX_FUNCTION_DETAIL_DOC_CHARS))
    if len(doc) <= effective_max_doc_chars:
        return doc, False, effective_max_doc_chars
    return doc[:effective_max_doc_chars].rstrip(), True, effective_max_doc_chars
