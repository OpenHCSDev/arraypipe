"""Runtime export choices shared by request declarations and execution."""

from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar

from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle


from arraypipe.registry import KeyedAutoRegistry

import gzip
import pickle
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self
from arraypipe.materialization.runtime_execution_validation import (
    ObservedAxisRuntimeArtifactsFields,
    RuntimeArtifactExecutionExpectation,
    RuntimeArtifactExecutionObservation,
    runtime_artifact_execution_failures,
    runtime_output_roots,
)
from arraypipe.materialization.runtime_export_models import RuntimeExportObservation
from arraypipe.context.processing_context import ExecutingContext
from arraypipe.orchestrator.execution_result import (
    ExecutionResult,
    RuntimeExecutionObservation,
)
from arraypipe.runtime.environment_provenance import RuntimeEnvironmentSnapshot
from arraypipe.dataset_sources.source_matching import SourceImageSetIdentityPolicy


ZMQ_RUNTIME_OBSERVATION_EXPORT_SCHEMA_VERSION = 8

ZMQ_RUNTIME_OUTCOME_EXPORT_SCHEMA_VERSION = 5

def _axis_membership_failures(
    expected_axis_ids: tuple[str, ...],
    observed_axis_ids: Mapping[str, object],
) -> tuple[str, ...]:
    """Compare execution coverage with compiler-owned axis membership."""

    expected = frozenset(expected_axis_ids)
    observed = frozenset(observed_axis_ids)
    failures = []
    if len(expected) != len(expected_axis_ids):
        failures.append("compiled execution contains duplicate axis identities")
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing:
        failures.append(f"compiled axes have no execution outcome: {missing!r}")
    if unexpected:
        failures.append(f"execution outcomes have no compiled axis: {unexpected!r}")
    return tuple(failures)

@dataclass(frozen=True, kw_only=True)
class SchemaVersionOutputRootsMixin:
    """Shared schema_version, output_roots, server_environment, and gzip-pickle I/O."""

    __slots__ = ()

    expected_schema_version: ClassVar[int]
    export_label: ClassVar[str]

    schema_version: int
    output_roots: tuple[Path, ...]
    server_environment: RuntimeEnvironmentSnapshot | None = None
    execution_id: str | None = None

    def write(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(target, "xb", compresslevel=1) as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def read(cls, path: Path) -> Self:
        with gzip.open(Path(path), "rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, cls):
            raise TypeError(
                f"{cls.export_label} must contain "
                f"{cls.__name__}, got {type(payload).__name__}."
            )
        if payload.schema_version != cls.expected_schema_version:
            raise ValueError(
                f"Unsupported {cls.export_label} schema version "
                f"{payload.schema_version!r}."
            )
        return payload

@dataclass(frozen=True, slots=True, kw_only=True)
class ZMQRuntimeExecutionOutcomeExport(SchemaVersionOutputRootsMixin):
    """Ordinary execution outcome without parent-side runtime-value retention."""

    expected_schema_version: ClassVar[int] = ZMQ_RUNTIME_OUTCOME_EXPORT_SCHEMA_VERSION
    export_label: ClassVar[str] = "ZMQ runtime outcome export"

    outcomes_by_axis: Mapping[str, ExecutionResult]
    compiled_axis_ids: tuple[str, ...]
    exports: RuntimeExportObservation | None = None

    @classmethod
    def from_execution(
        cls,
        *,
        runtime_contexts: Mapping[str, ExecutingContext],
        output_dataset_root: Path,
        execution_results: Mapping[str, ExecutionResult],
        runtime_observations: tuple[RuntimeExecutionObservation, ...],
        server_environment: RuntimeEnvironmentSnapshot | None = None,
        execution_id: str | None = None,
    ) -> ZMQRuntimeExecutionOutcomeExport:
        output_roots = runtime_output_roots(runtime_contexts, output_dataset_root)
        return cls(
            schema_version=ZMQ_RUNTIME_OUTCOME_EXPORT_SCHEMA_VERSION,
            outcomes_by_axis={
                str(axis_id): result.without_runtime_observation()
                for axis_id, result in execution_results.items()
            },
            output_roots=tuple(Path(root) for root in output_roots),
            server_environment=server_environment,
            execution_id=execution_id,
            compiled_axis_ids=tuple(str(axis_id) for axis_id in runtime_contexts),
            exports=RuntimeExportObservation.from_runtime_observations(runtime_observations),
        )

    @property
    def axis_count(self) -> int:
        return len(self.outcomes_by_axis)

    def _unsuccessful_axes(self) -> dict[str, str]:
        unsuccessful: dict[str, str] = {}
        for axis_id, outcome in self.outcomes_by_axis.items():
            outcome.collect_unsuccessful_axis(axis_id, unsuccessful)
        return unsuccessful

    @property
    def successful_axis_count(self) -> int:
        return len(self.outcomes_by_axis) - len(self._unsuccessful_axes())

    def require_successful_axes(self) -> None:
        membership_failures = _axis_membership_failures(
            self.compiled_axis_ids,
            self.outcomes_by_axis,
        )
        unsuccessful = self._unsuccessful_axes()
        failures = list(membership_failures)
        if unsuccessful:
            failures.append(f"Unsuccessful execution axes: {unsuccessful!r}.")
        if failures:
            raise RuntimeError("\n".join(failures))

@dataclass(frozen=True, slots=True, kw_only=True)
class ZMQRuntimeExecutionObservationExport(
    ObservedAxisRuntimeArtifactsFields,
    SchemaVersionOutputRootsMixin,
):
    """Pickle-safe runtime observation emitted by a ZMQ server execution."""

    expected_schema_version: ClassVar[int] = (
        ZMQ_RUNTIME_OBSERVATION_EXPORT_SCHEMA_VERSION
    )
    export_label: ClassVar[str] = "ZMQ runtime observation export"

    expectation: RuntimeArtifactExecutionExpectation
    execution_success_by_axis: Mapping[str, bool]
    source_image_set_identity_policy: SourceImageSetIdentityPolicy = field(
        default_factory=SourceImageSetIdentityPolicy
    )

    @classmethod
    def from_execution(
        cls,
        *,
        runtime_contexts: Mapping[str, ExecutingContext],
        output_dataset_root: Path,
        executed_contexts: Mapping[str, ExecutingContext],
        execution_results: Mapping[str, ExecutionResult],
        runtime_observations: tuple[RuntimeExecutionObservation, ...],
        server_environment: RuntimeEnvironmentSnapshot | None = None,
        execution_id: str | None = None,
    ) -> ZMQRuntimeExecutionObservationExport:
        output_roots = runtime_output_roots(runtime_contexts, output_dataset_root)
        observation = RuntimeArtifactExecutionObservation.from_contexts(
            executed_contexts, runtime_observations=runtime_observations
        )
        execution_success_by_axis: dict[str, bool] = {}
        for axis_id, result in execution_results.items():
            result.record_execution_success(str(axis_id), execution_success_by_axis)
        return cls(
            schema_version=ZMQ_RUNTIME_OBSERVATION_EXPORT_SCHEMA_VERSION,
            expectation=RuntimeArtifactExecutionExpectation.from_executed_contexts(
                executed_contexts
            ),
            records_by_axis=dict(observation.records_by_axis),
            exports=observation.exports,
            output_roots=tuple(Path(root) for root in output_roots),
            execution_success_by_axis=execution_success_by_axis,
            source_image_set_identity_policy=(
                observation.source_image_set_identity_policy
            ),
            server_environment=server_environment,
            execution_id=execution_id,
        )

    def observation(self) -> RuntimeArtifactExecutionObservation:
        return RuntimeArtifactExecutionObservation(
            records_by_axis={
                str(axis_id): tuple(records)
                for axis_id, records in self.records_by_axis.items()
            },
            exports=self.exports,
            source_image_set_identity_policy=(self.source_image_set_identity_policy),
        )

    @property
    def axis_count(self) -> int:
        return len(self.execution_success_by_axis)

    def execution_failures(self) -> tuple[str, ...]:
        membership_failures = _axis_membership_failures(
            tuple(item.axis_id for item in self.expectation.axis_expectations),
            self.execution_success_by_axis,
        )
        failed = tuple(
            axis_id
            for axis_id, success in self.execution_success_by_axis.items()
            if not success
        )
        if failed:
            return (*membership_failures, f"unsuccessful execution axes: {failed!r}")
        return membership_failures

    def require_valid_observation(self) -> RuntimeArtifactExecutionObservation:
        """Return the observation after validating execution and artifact outputs."""

        observation = self.observation()
        failures = (
            *self.execution_failures(),
            *runtime_artifact_execution_failures(self.expectation, observation),
        )
        if failures:
            raise RuntimeError(
                "ZMQ runtime execution violated compiled expectations:\n"
                + "\n".join(f"- {failure}" for failure in failures)
            )
        return observation



class ZMQRuntimeObservationExportScope(KeyedAutoRegistry, registry_key="name"):
    """Amount of runtime evidence requested from an ordinary execution.

    ``name`` is the scope's spelling on the wire and in agent requests.
    """

    name: ClassVar[str | None]
    retains_runtime_values: ClassVar[bool]
    """Workers return their full runtime values for the export."""

    @classmethod
    def check_export_path(cls, export_path: object) -> None:
        """Reject a request that lacks the export path this scope needs."""

    @staticmethod
    def named(value: str) -> type[ZMQRuntimeObservationExportScope]:
        scope = ZMQRuntimeObservationExportScope.__registry__.get(value)
        if scope is None:
            raise ValueError(f"Unknown runtime observation export scope: {value!r}.")
        return scope

    @staticmethod
    @abstractmethod
    def export(
        *,
        execution_bundle: CompiledExecutionBundle,
        output_dataset_root,
        execution_results,
        server_environment,
        execution_id: str,
    ):
        """Build this scope's runtime export from one finished execution."""


class ExportRuntimeValues(ZMQRuntimeObservationExportScope):
    """Export the full runtime values."""

    name = "values"
    retains_runtime_values = True

    @staticmethod
    def export(
        *, execution_bundle, output_dataset_root, execution_results, server_environment, execution_id
    ):

        return ZMQRuntimeExecutionObservationExport.from_execution(
            runtime_contexts=execution_bundle.runtime_contexts,
            output_dataset_root=output_dataset_root,
            executed_contexts=execution_results.executed_contexts,
            execution_results=execution_results,
            runtime_observations=execution_results.runtime_observations,
            server_environment=server_environment,
            execution_id=execution_id,
        )


class ExportRuntimeOutcomes(ZMQRuntimeObservationExportScope):
    """Export per-axis outcomes and exports, without array values."""

    name = "outcomes"
    retains_runtime_values = False

    @classmethod
    def check_export_path(cls, export_path: object) -> None:
        if export_path is None:
            raise ValueError("Outcome observation requires an export path.")

    @staticmethod
    def export(
        *, execution_bundle, output_dataset_root, execution_results, server_environment, execution_id
    ):

        return ZMQRuntimeExecutionOutcomeExport.from_execution(
            runtime_contexts=execution_bundle.runtime_contexts,
            output_dataset_root=output_dataset_root,
            execution_results=execution_results,
            runtime_observations=execution_results.runtime_observations,
            server_environment=server_environment,
            execution_id=execution_id,
        )
