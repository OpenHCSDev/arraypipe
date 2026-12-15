"""Runtime export choices shared by request declarations and execution."""

from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar

from arraypipe.array_pipeline.compiled_execution import CompiledExecutionBundle
from arraypipe.runtime.zmq.zmq_execution_observation import (
    ZMQRuntimeExecutionObservationExport,
    ZMQRuntimeExecutionOutcomeExport,
)


from arraypipe.registry import KeyedAutoRegistry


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
