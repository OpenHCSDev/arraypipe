from __future__ import annotations

import hashlib
from dataclasses import dataclass


class ValidationError(Exception):
    """Exception raised when custom function code is invalid.

    Attributes:
        message: Human-readable error description
        line_number: Optional line number where error occurred
        code_snippet: Optional code snippet showing the error
    """

    def __init__(self, message: str, line_number: int = 0, code_snippet: str = ""):
        self.message = message
        self.line_number = line_number
        self.code_snippet = code_snippet
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Format error message with line number and code snippet if available."""
        parts = [self.message]
        if self.line_number > 0:
            parts.append(f"Line {self.line_number}")
        if self.code_snippet:
            parts.append(f"Code: {self.code_snippet}")
        return " | ".join(parts)

    @classmethod
    def at_line(cls, message: str, code: str, line_number: int) -> ValidationError:
        """The error for one line of ``code`` (0 for none), quoting that line."""
        lines = code.splitlines()
        on_a_line = 0 < line_number <= len(lines)
        return cls(
            message,
            line_number,
            lines[line_number - 1].strip() if on_a_line else "",
        )

    def __copy__(self) -> ValidationError:
        """Copy declared values without reformatting an already formatted arg."""
        error = type(self)(self.message, self.line_number, self.code_snippet)
        error.__dict__.update(self.__dict__)
        return error


@dataclass(frozen=True, slots=True)
class CustomFunctionSource:
    """Content identity of one persisted custom-function declaration."""

    function_name: str
    content_sha256: str

    @staticmethod
    def content_digest(source_bytes: bytes) -> str:
        """The exact byte identity used by preparation, persistence and observers."""
        return hashlib.sha256(source_bytes).hexdigest()


@dataclass(frozen=True, slots=True)
class CustomFunctionSourceRevision:
    """Exact persisted source set owned by ``CustomFunctionManager``."""

    sources: tuple[CustomFunctionSource, ...]

    @property
    def function_names(self) -> frozenset[str]:
        """Return declaration names derived from the manager's file convention."""
        return frozenset(source.function_name for source in self.sources)


@dataclass(frozen=True, slots=True)
class CustomFunctionSourceSnapshot:
    """Exact source bytes with their content proof."""

    source: CustomFunctionSource
    content: bytes

    @property
    def file_name(self) -> str:
        return f"{self.source.function_name}.py"

    @property
    def code(self) -> str:
        """The source text; a source that is not UTF-8 is invalid."""
        try:
            return self.content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValidationError(
                f"Persisted custom function '{self.file_name}' is not UTF-8."
            ) from exc

    def require_declared_name(self, declared_name: str) -> None:
        """A persisted source declares the function its file is named after."""
        if declared_name != self.source.function_name:
            raise ValidationError(
                f"Persisted custom function '{self.file_name}' declares "
                f"'{declared_name}'. The filename and declaration "
                "name must match."
            )
