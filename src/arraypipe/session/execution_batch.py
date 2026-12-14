"""Execution state of the session's current batch."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import ClassVar

from arraypipe.execution.execution_state import (
    ExecutionCompleted,
    TerminalExecutionStatus,
    parse_terminal_status,
)



@dataclass(frozen=True, slots=True)
class ExecutionBatchMember(ABC):
    """All runtime facts owned for one dataset in the current batch."""

    active: ClassVar[bool]
    """Whether the dataset is still executing in this batch."""

    execution_id: str | None = None

    @property
    @abstractmethod
    def current_terminal_status(self) -> type[TerminalExecutionStatus] | None:
        """Current row activity, distinct from this member's batch outcome."""

    @abstractmethod
    def active_dataset_paths(self, dataset_scope: str) -> tuple[str, ...]:
        """Yield ``(dataset_scope,)`` when active, else ``()``."""

    def with_execution(self, execution_id: str) -> ExecutionBatchMember:
        return replace(self, execution_id=execution_id)

    def with_terminal_status(
        self,
        status: str | type[TerminalExecutionStatus],
    ) -> TerminatedExecutionBatchMember:
        return TerminatedExecutionBatchMember(
            execution_id=self.execution_id,
            terminal_status=parse_terminal_status(status),
        )

    def without_execution(self) -> ExecutionBatchMember:
        return replace(self, execution_id=None)

    @abstractmethod
    def supersede(self) -> ExecutionBatchMember:
        """End terminal row activity while retaining the completed batch outcome."""

    @abstractmethod
    def for_member_terminal_items(self, dataset_scope: str):
        """Handle member presence for ExecutionBatchRuntime.terminal_items."""


@dataclass(frozen=True, slots=True)
class ActiveExecutionBatchMember(ExecutionBatchMember):
    """A dataset in the current batch that has not yet terminated."""

    active = True

    @property
    def current_terminal_status(self) -> type[TerminalExecutionStatus] | None:
        return None

    def active_dataset_paths(self, dataset_scope: str) -> tuple[str, ...]:
        return (dataset_scope,)

    def supersede(self) -> ExecutionBatchMember:
        raise RuntimeError("Cannot supersede an active execution batch member.")

    def for_member_terminal_items(self, dataset_scope: str):
        del dataset_scope
        return ()


@dataclass(frozen=True, slots=True)
class TerminatedExecutionBatchMember(ExecutionBatchMember):
    """A dataset in the current batch that has reached a terminal outcome."""

    active = False

    terminal_status: type[TerminalExecutionStatus] = ExecutionCompleted
    superseded: bool = False

    @property
    def current_terminal_status(self) -> type[TerminalExecutionStatus] | None:
        return None if self.superseded else self.terminal_status

    def active_dataset_paths(self, dataset_scope: str) -> tuple[str, ...]:
        del dataset_scope
        return ()

    def supersede(self) -> ExecutionBatchMember:
        return replace(self, execution_id=None, superseded=True)

    def for_member_terminal_items(self, dataset_scope: str):
        yield (dataset_scope, self.terminal_status)


@dataclass(frozen=True, slots=True)
class ExecutionBatchDataset:
    """Bound per-dataset handle on one ExecutionBatchRuntime."""

    runtime: ExecutionBatchRuntime
    dataset_scope: str

    def record_execution(self, execution_id: str) -> None:
        """Associate the runtime identity returned for this batch member."""

        member = self.runtime._require_batch_member(self.dataset_scope)
        self.runtime._members_by_dataset[self.dataset_scope] = member.with_execution(
            execution_id
        )

    @property
    def execution_id(self) -> str | None:
        member = self.runtime._members_by_dataset.get(self.dataset_scope)
        return None if member is None else member.execution_id

    def mark_terminal(
        self,
        status: str | type[TerminalExecutionStatus],
    ) -> None:
        member = self.runtime._require_batch_member(self.dataset_scope)
        self.runtime._members_by_dataset[self.dataset_scope] = (
            member.with_terminal_status(status)
        )

    @property
    def is_active(self) -> bool:
        member = self.runtime._members_by_dataset.get(self.dataset_scope)
        return member is not None and bool(
            member.active_dataset_paths(self.dataset_scope)
        )

    @property
    def terminal_status(self) -> type[TerminalExecutionStatus] | None:
        member = self.runtime._members_by_dataset.get(self.dataset_scope)
        return None if member is None else member.current_terminal_status

    def supersede_terminal(self) -> str | None:
        """End terminal row activity while retaining the completed batch outcome."""
        member = self.runtime._members_by_dataset.get(self.dataset_scope)
        if member is None:
            return None
        self.runtime._members_by_dataset[self.dataset_scope] = member.supersede()
        return member.execution_id

    def retire_execution(self) -> str | None:
        """Retire this runtime identity while preserving its batch outcome."""

        member = self.runtime._members_by_dataset.get(self.dataset_scope)
        if member is None:
            return None
        self.runtime._members_by_dataset[self.dataset_scope] = (
            member.without_execution()
        )
        return member.execution_id

    def remove(self) -> str | None:
        """Remove this dataset and every execution fact owned for it."""

        member = self.runtime._members_by_dataset.pop(self.dataset_scope, None)
        return None if member is None else member.execution_id


class ExecutionBatchRuntime:
    """Sole mutable authority for one manager execution batch."""

    def __init__(self) -> None:
        self._members_by_dataset: dict[str, ExecutionBatchMember] = {}

    def __getitem__(self, dataset_scope: str) -> ExecutionBatchDataset:
        """Bind batch-member queries and updates to one dataset scope."""
        return ExecutionBatchDataset(self, dataset_scope)

    def begin_batch(self, dataset_scopes: Iterable[str]) -> None:
        self._members_by_dataset = {
            dataset_scope: ActiveExecutionBatchMember()
            for dataset_scope in dict.fromkeys(str(path) for path in dataset_scopes)
        }

    @property
    def active_datasets(self) -> tuple[str, ...]:
        """Derive active members from batch membership and terminal outcomes."""

        return tuple(
            active_path
            for dataset_scope, member in self._members_by_dataset.items()
            for active_path in member.active_dataset_paths(dataset_scope)
        )

    def terminal_items(self) -> tuple[tuple[str, TerminalExecutionStatus], ...]:
        """Project terminal outcomes in stable batch order."""

        return tuple(
            _item
            for dataset_scope, member in self._members_by_dataset.items()
            for _item in member.for_member_terminal_items(dataset_scope)
        )

    def clear_batch(self) -> None:
        self._members_by_dataset.clear()

    def all_batch_terminal(self) -> bool:
        return all(not member.active for member in self._members_by_dataset.values())

    def terminal_counts(self) -> tuple[int, int]:
        statuses = tuple(status for _dataset_scope, status in self.terminal_items())
        completed = sum(
            1 for status in statuses if status is ExecutionCompleted
        )
        failed = sum(status.answer_counts_as_failed() for status in statuses)
        return completed, failed

    def _require_batch_member(self, dataset_scope: str) -> ExecutionBatchMember:
        try:
            return self._members_by_dataset[dataset_scope]
        except KeyError:
            raise KeyError(
                f"Dataset {dataset_scope!r} is not a member of the active batch"
            ) from None
