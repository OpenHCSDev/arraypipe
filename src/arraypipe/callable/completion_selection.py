"""Execution-owned completion choices, separate from callable declarations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from arraypipe.callable.completion_reuse import CompletionReuse


class CompletionSelection(ABC):
    """Choose reuse for an invocation without mutating its shared callable.

    Applications own selection meaning, such as one operation or an ordered
    suffix. The executor still resolves every declared producer and validates
    its artifacts; selection never removes dependency declarations.
    """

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
