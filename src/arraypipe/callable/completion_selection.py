"""Execution-owned completion choices, separate from callable declarations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from arraypipe.callable.completion_reuse import CompletionReuse


class CompletionSelection(ABC):
    """Choose reuse for an invocation without mutating its shared callable.

    Applications own selection meaning, such as one operation or an ordered
    suffix. The executor still resolves every declared producer and validates
    its artifacts; selection never removes dependency declarations.
    """

    def admit_execution(self) -> None:
        """Admit this invocation's explicit completion choices before acquisition."""

    @abstractmethod
    def reuse_for(
        self,
        step_index: int,
        declared: CompletionReuse,
    ) -> CompletionReuse:
        """Return this execution's completion policy for the compiled step."""


@dataclass(frozen=True, slots=True)
class DeclaredCompletions(CompletionSelection):
    """Use each callable's declared policy, unchanged."""

    def reuse_for(self, step_index: int, declared: CompletionReuse) -> CompletionReuse:
        return declared


@dataclass(frozen=True, slots=True)
class CompletionOverrides(CompletionSelection):
    """An invocation's explicit overrides; all other steps keep their declaration.

    Copy the input mapping so edits to a caller's selection cannot change an
    invocation already being executed. Indices refer to the compiled pipeline.
    """

    overrides: Mapping[int, CompletionReuse]

    def __post_init__(self) -> None:
        object.__setattr__(self, "overrides", MappingProxyType(dict(self.overrides)))

    def admit_execution(self) -> None:
        for policy in self.overrides.values():
            policy.admit_execution()

    def reuse_for(self, step_index: int, declared: CompletionReuse) -> CompletionReuse:
        return self.overrides.get(step_index, declared)
