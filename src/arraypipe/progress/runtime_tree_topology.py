from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

from arraypipe.progress.projection import (
    CompleteSubjectRuntimeState,
    ExecutingSubjectRuntimeState,
    FailedSubjectRuntimeState,
    QueuedSubjectRuntimeState,
    SubjectRuntimeState,
)
from arraypipe.progress.runtime_tree_nodes import RuntimeTreeNode
from arraypipe.progress.types import ProgressEvent
from metaclass_registry.strategies import (
    AlwaysMatchesContextMixin,
    MostDerivedContextStrategyMixin,
)


@dataclass(frozen=True)
class RuntimeExecutionTopology:
    """Typed topology inputs used by runtime tree projection."""

    worker_assignments: Mapping[tuple[str, str], Mapping[str, Sequence[str]]]
    known_partition_values: Mapping[tuple[str, str], Sequence[str]]
    step_names: Mapping[tuple[str, str, str], Mapping[int, str]]

    @classmethod
    def from_events(
        cls,
        executions: Mapping[str, Sequence[ProgressEvent]],
    ) -> RuntimeExecutionTopology:
        """Derive current topology from the retained event snapshot."""

        known_partition_values: dict[tuple[str, str], tuple[str, ...]] = {}
        worker_assignments: dict[
            tuple[str, str],
            dict[str, tuple[str, ...]],
        ] = {}
        step_name_sequences: dict[tuple[str, str], tuple[str, ...]] = {}
        events_by_subject: dict[tuple[str, str], list[ProgressEvent]] = defaultdict(list)

        for execution_id, events in executions.items():
            for event in sorted(events, key=lambda candidate: candidate.timestamp):
                key = (execution_id, event.subject_id)
                events_by_subject[key].append(event)
                event.for_event_from_events(known_partition_values, key, worker_assignments, step_name_sequences)

        step_names: dict[tuple[str, str, str], dict[int, str]] = {}
        for key, assignments in worker_assignments.items():
            if key not in known_partition_values:
                known_partition_values[key] = tuple(
                    axis_id for axis_ids in assignments.values() for axis_id in axis_ids
                )

        for key, names in step_name_sequences.items():
            execution_id, subject_id = key
            for axis_id in known_partition_values.get(key, ()):
                step_names[(execution_id, subject_id, axis_id)] = {
                    index: name for index, name in enumerate(names)
                }

        for key, events in events_by_subject.items():
            subject_assignments = worker_assignments.get(key)
            if subject_assignments is None:
                continue
            for event in events:
                event.validate_worker_slot_assignment(subject_assignments)

        return cls(
            worker_assignments=worker_assignments,
            known_partition_values=known_partition_values,
            step_names=step_names,
        )


@dataclass(frozen=True)
class RuntimeTreeWorkerStatusContext:
    partition_nodes: Sequence[RuntimeTreeNode]
    execution_started: bool

    def count_for_state(self, state: type[SubjectRuntimeState]) -> int:
        return sum(1 for node in self.partition_nodes if node.runtime_state is state)


class RuntimeTreeWorkerStatusStrategy(
    MostDerivedContextStrategyMixin[RuntimeTreeWorkerStatusContext],
):
    """Core strategy for projecting a worker runtime tree status."""

    def status(self, context: RuntimeTreeWorkerStatusContext) -> str:
        raise NotImplementedError


class ActiveWorkerStatus(
    AlwaysMatchesContextMixin[RuntimeTreeWorkerStatusContext],
    RuntimeTreeWorkerStatusStrategy,
):
    strategy_key = "active"

    def status(self, context: RuntimeTreeWorkerStatusContext) -> str:
        return f"⚙️ {context.count_for_state(ExecutingSubjectRuntimeState)} active"


class FailedWorkerStatus(ActiveWorkerStatus):
    strategy_key = "failed"

    def matches(self, context: RuntimeTreeWorkerStatusContext) -> bool:
        return context.count_for_state(FailedSubjectRuntimeState) > 0

    def status(self, context: RuntimeTreeWorkerStatusContext) -> str:
        return f"❌ {context.count_for_state(FailedSubjectRuntimeState)} failed"


class CompleteWorkerStatus(ActiveWorkerStatus):
    strategy_key = "complete"

    def matches(self, context: RuntimeTreeWorkerStatusContext) -> bool:
        return context.count_for_state(CompleteSubjectRuntimeState) == len(
            context.partition_nodes
        )

    def status(self, context: RuntimeTreeWorkerStatusContext) -> str:
        del context
        return "✅ Complete"


class QueuedWorkerStatus(ActiveWorkerStatus):
    strategy_key = "queued"

    def matches(self, context: RuntimeTreeWorkerStatusContext) -> bool:
        return context.count_for_state(QueuedSubjectRuntimeState) == len(
            context.partition_nodes
        )

    def status(self, context: RuntimeTreeWorkerStatusContext) -> str:
        return "⚙️ Starting" if context.execution_started else "⏳ Queued"
