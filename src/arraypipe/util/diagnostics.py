"""Shared kernel diagnostic value types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True, kw_only=True)
class ExceptionDiagnosticFields:
    """Shared exception type name and message for structured failure payloads."""

    exception_type: str
    message: str

    @classmethod
    def from_exception(cls, exception: BaseException) -> Self:
        return cls(
            exception_type=type(exception).__name__,
            message=str(exception),
        )
