from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from arraypipe.agent.dto.function_parameter_dto import (
    FunctionArtifactSpec,
    SuppliedAtRuntime,
    SuppliedByAgent,
)
from arraypipe.agent.dto.functions import FunctionDetail


@dataclass(frozen=True, slots=True)
class _CallableValueReference:
    import_path: str
    name: str
    kwargs: str | None = None
    kwarg_names: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.name} ({self.import_path})"

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[object, object],
    ) -> _CallableValueReference | None:
        kind = value.get("kind")
        import_path = value.get("import_path")
        name = value.get("name")
        if kind != "callable" or not isinstance(import_path, str) or not isinstance(name, str):
            return None
        return cls(import_path=import_path, name=name)

    @classmethod
    def from_sequence(
        cls,
        value: Sequence[object],
    ) -> _CallableValueReference | None:
        if len(value) != 2:
            return None
        first, second = value
        if not isinstance(first, Mapping):
            return None
        reference = cls.from_mapping(first)
        if reference is None:
            return None
        if not isinstance(second, Mapping):
            return reference
        return cls(
            import_path=reference.import_path,
            name=reference.name,
            kwargs=_kwargs_summary(second),
            kwarg_names=tuple(str(key) for key in second),
        )


def _kwargs_summary(value: Mapping[object, object]) -> str | None:
    if not value:
        return None
    parts = []
    for key, item in value.items():
        parts.append(f"{key}={_bounded_value_text(item)}")
    return ", ".join(parts)


def _function_artifact_for_parameter(
    detail: FunctionDetail,
    parameter_name: str,
) -> FunctionArtifactSpec | None:
    contract = detail.runtime_contract
    if contract is None:
        return None
    for artifact in contract.artifact_inputs:
        if artifact.name == parameter_name:
            return artifact
    return None


def _function_detail_context_lines(
    detail: FunctionDetail,
    *,
    active_kwarg_names: tuple[str, ...],
) -> list[str]:
    lines = [
        f"  function_id: {detail.entry.function_id}",
        f"  signature: {detail.entry.signature}",
    ]
    if detail.entry.summary:
        lines.append(f"  summary: {detail.entry.summary}")
    lines.extend(_active_kwarg_context_lines(detail, active_kwarg_names))
    runtime_parameter_lines = _runtime_parameter_context_lines(detail)
    if runtime_parameter_lines:
        lines.append(f"  runtime supplied: {', '.join(runtime_parameter_lines)}")
    artifact_output_lines = _artifact_output_context_lines(detail)
    if artifact_output_lines:
        lines.append(f"  artifact outputs: {', '.join(artifact_output_lines)}")
    doc_lines = _doc_excerpt_lines(detail.doc)
    if doc_lines:
        lines.extend(doc_lines)
    return lines


def _active_kwarg_context_lines(
    detail: FunctionDetail,
    active_kwarg_names: tuple[str, ...],
) -> list[str]:
    if not active_kwarg_names:
        return []
    parameter_by_name = {
        parameter.name: parameter
        for parameter in detail.parameters
        if issubclass(parameter.supplied_by, SuppliedByAgent)
    }
    lines = ["  active kwargs:"]
    for name in active_kwarg_names:
        parameter = parameter_by_name.get(name)
        if parameter is None:
            lines.append(f"    - {name}: not an agent-settable parameter")
            continue
        pieces = [name]
        if parameter.annotation:
            pieces.append(f"type={parameter.annotation}")
        parameter.for_parameter_active_kwarg_context_lines(pieces)
        if parameter.required:
            pieces.append("required=True")
        if parameter.description:
            pieces.append(parameter.description)
        lines.append(f"    - {', '.join(pieces)}")
    return lines


def _runtime_parameter_context_lines(detail: FunctionDetail) -> list[str]:
    return [
        f"{parameter.name} ({parameter.supplied_by.name})"
        for parameter in detail.parameters
        if issubclass(parameter.supplied_by, SuppliedAtRuntime)
    ]


def _artifact_output_context_lines(detail: FunctionDetail) -> list[str]:
    contract = detail.runtime_contract
    if contract is None:
        return []
    return [
        f"{artifact.name}:{artifact.kind}" for artifact in contract.artifact_outputs
    ]


def _doc_excerpt_lines(doc: str | None) -> list[str]:
    if not doc:
        return []
    excerpt = doc.strip()
    if not excerpt:
        return []
    if len(excerpt) > 800:
        excerpt = f"{excerpt[:797].rstrip()}..."
    return ["  doc excerpt:", *(f"    {line}" for line in excerpt.splitlines())]


def _bounded_value_text(value: object) -> str:
    text = repr(value)
    if len(text) <= 120:
        return text
    return f"{text[:117]}..."
