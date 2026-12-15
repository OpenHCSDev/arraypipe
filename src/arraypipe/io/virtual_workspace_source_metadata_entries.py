"""Metadata entries and execution-scope mapping for virtual workspaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar

from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.axes.component_group_scope import RuntimeExecutionAxisScope
from arraypipe.io.virtual_workspace_metadata_schema import (
    FIELDS,
    JsonValue,
    VirtualWorkspaceMappingSection,
)
from arraypipe.dataset_sources.source_metadata import SourceMetadataMapping
from arraypipe.dataset_sources.source_metadata_records import DurableSourceMetadata



@dataclass(frozen=True)
class _ExecutionScopeMapping:
    fixed_component_values: Sequence[object] = ()
    component: str | None = None
    value: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, JsonValue]) -> _ExecutionScopeMapping:
        return cls(
            fixed_component_values=value.get("fixed_component_values", ()),
            component=value.get("component"),
            value=value.get("value"),
        )

    def to_runtime_scope(self, axis_id: str) -> RuntimeExecutionAxisScope:
        fixed_components = tuple(self.parsed_fixed_components())
        scope_factory = RuntimeExecutionAxisScope.for_axis(axis_id)
        if self.component is None and self.value is None:
            return scope_factory.unscoped(
                fixed_component_values=fixed_components,
            )
        if self.component is None or self.value is None:
            raise ValueError(
                "RuntimeExecutionAxisScope component and value must be declared "
                "together."
            )
        return scope_factory.from_raw(
            component=AxisFamily.active().named(str(self.component)),
            value=str(self.value),
            fixed_component_values=fixed_components,
        )

    def parsed_fixed_components(self) -> list[tuple[str, str]]:
        fixed_value = self.fixed_component_values
        if not isinstance(fixed_value, Sequence) or isinstance(
            fixed_value, (str, bytes)
        ):
            raise RuntimeError(
                "virtual_workspace source_projection execution_scope fixed "
                "components must be a sequence."
            )
        fixed_components: list[tuple[str, str]] = []
        for item in fixed_value:
            if (
                not isinstance(item, Sequence)
                or isinstance(item, (str, bytes))
                or len(item) != 2
            ):
                raise RuntimeError(
                    "virtual_workspace source_projection execution_scope fixed "
                    "components must be two-item sequences."
                )
            fixed_components.append(
                (AxisFamily.active().named(str(item[0])), str(item[1]))
            )
        return fixed_components


@dataclass(frozen=True)
class VirtualWorkspaceSourceMetadataEntries(
    VirtualWorkspaceMappingSection[SourceMetadataMapping]
):
    """Validated source metadata entries for one virtual-workspace subdirectory."""

    section_field: ClassVar[str] = FIELDS.SOURCE_METADATA
    section_error_message: ClassVar[str] = (
        "virtual_workspace source metadata must be a path-keyed mapping."
    )

    @classmethod
    def _decode_entry(cls, value: JsonValue) -> SourceMetadataMapping:
        return cls.normalize_metadata_fields(value)

    @staticmethod
    def normalize_metadata_fields(metadata_fields: JsonValue) -> SourceMetadataMapping:
        if not isinstance(metadata_fields, Mapping):
            raise RuntimeError(
                "virtual_workspace source metadata values must be mappings."
            )
        return DurableSourceMetadata.from_mapping(metadata_fields)

    def metadata_for(self, virtual_path: str) -> SourceMetadataMapping:
        metadata = self.entries.get(virtual_path)
        if metadata is None:
            return MappingProxyType({})
        return metadata
