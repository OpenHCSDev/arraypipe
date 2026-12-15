"""Pipeline and step-level dataset source-binding configuration."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Self

from objectstate import get_base_type_for_lazy

from arraypipe.config.input_source import InputSource
from arraypipe.config.pipeline_config import (
    Enableable,
    global_pipeline_config,
    register_config_section_module,
)
from arraypipe.dataset_sources.source_metadata import (
    SourceMetadataFields,
    SourceMetadataMapping,
    SourceMetadataScalar,
    coerce_source_metadata_scalar,
    source_metadata_scalar,
)
from arraypipe.util.field_spec import FieldSpec
from arraypipe.dataset_sources.source_binding_plans import CompiledSourceBindingPlan
from arraypipe.dataset_sources.source_bindings import NamedSourceBinding
from arraypipe.dataset_sources.source_bindings_resolution import (
    SourceBindingsPlanResolutionMixin,
)


@global_pipeline_config(
    inherit_as_none=False,
    preview_label="SRC",
    abbreviation="src",
)
@dataclass(frozen=True)
class SourceBindingsConfig(SourceBindingsPlanResolutionMixin):
    """Canonical pipeline declaration for selecting and naming dataset sources.

    Normal dataset initialization resolves these bindings over exact planes emitted
    by the image stores. Embedded partition and axis coordinates are preserved;
    an absent axis becomes ``"1"`` only when its store declares that axis absent
    or singleton. Conflicting dataset, plane, or component identities fail
    explicitly instead of being selected by a fallback.
    """

    def __post_init__(self) -> None:
        self._normalize_source_bindings_fields()

    def resolved_source_locations(self, source_root: Path) -> Self:
        """Return this config with every path-bearing declaration resolved."""

        return replace(
            self,
            bindings=tuple(
                binding.with_resolved_explicit_source(source_root)
                for binding in self.binding_declarations
            ),
            image_plane_sources=tuple(
                source.resolved(source_root) for source in self.image_plane_sources
            ),
            imported_metadata_tables=tuple(
                table.resolved(source_root) for table in self.imported_metadata_tables
            ),
        )

    def resolved_imported_metadata_locations(
        self,
        source_root: Path,
        *,
        portable_roots: Sequence[Path] = (),
    ) -> Self:
        """Resolve imported tables through their nominal path authority."""

        return replace(
            self,
            imported_metadata_tables=tuple(
                table.resolved(source_root, portable_roots=portable_roots)
                for table in self.imported_metadata_tables
            ),
        )

    def coerce_metadata_scalar(
        self,
        field_name: str,
        value: SourceMetadataScalar,
    ) -> SourceMetadataScalar:
        """Apply the exact declared source-metadata field dtype."""

        field_spec = next(
            (field for field in self.metadata_fields if field.name == field_name),
            None,
        )
        if field_spec is None:
            return source_metadata_scalar(value)
        coerced = field_spec.coerce_scalar(value)
        return coerce_source_metadata_scalar(field_name, coerced)

    def metadata_fields_for_realized_source_metadata(
        self,
        realized_source_metadata: Iterable[SourceMetadataMapping],
    ) -> tuple[FieldSpec, ...]:
        """Merge declarations with realized non-key source-literal fields."""

        return self.metadata_fields_for_literal_types(
            SourceMetadataFields.literal_field_types(realized_source_metadata)
        )

    @property
    def is_empty(self) -> bool:
        """Whether this declaration declares nothing: every field at its default."""

        default = SourceBindingsConfig()
        return all(
            getattr(self, item.name) == getattr(default, item.name)
            for item in fields(SourceBindingsConfig)
        )

    def compiled_plan(
        self,
        *,
        selected_bindings: tuple[NamedSourceBinding, ...] | None = None,
        realized_source_metadata: Iterable[SourceMetadataMapping] | None = None,
    ) -> CompiledSourceBindingPlan:
        """Freeze these declarations into one step's compiled plan."""

        return CompiledSourceBindingPlan(
            bindings=(
                self.binding_declarations
                if selected_bindings is None
                else selected_bindings
            ),
            metadata_rules=self.metadata_rule_declarations,
            match_plan=self.match_plan,
            metadata_fields=(
                tuple(self.metadata_fields or ())
                if realized_source_metadata is None
                else self.metadata_fields_for_realized_source_metadata(
                    realized_source_metadata
                )
            ),
            source_stack_components=self.source_stack_components,
            source_spatial_domain=self.source_spatial_domain,
        )

    def resolve_defaults(self) -> SourceBindingsConfig:
        """Return concrete source-binding defaults from eager or lazy config values."""
        lazy_base_type = get_base_type_for_lazy(type(self))
        if lazy_base_type is not None:
            concrete_defaults = SourceBindingsConfig()
            return SourceBindingsConfig(
                **{
                    item.name: (
                        resolved
                        if (
                            resolved := type(self).__getattribute__(
                                self,
                                item.name,
                            )
                        )
                        is not None
                        else object.__getattribute__(concrete_defaults, item.name)
                    )
                    for item in fields(SourceBindingsConfig)
                    if item.init
                }
            )
        return self

    def as_shown_pipeline_and_step_pair(
        self,
        pipeline_source_bindings: SourceBindingsConfig,
        empty_step_bindings: SourceBindingsConfig,
    ) -> tuple[SourceBindingsConfig, SourceBindingsConfig]:
        """Return ``(pipeline_bindings, step_bindings)`` when this config is shown in the editor."""
        del pipeline_source_bindings
        return self, empty_step_bindings


@global_pipeline_config(
    preview_label="STEP_SRC",
    abbreviation="step_src",
)
@dataclass(frozen=True)
class StepSourceBindingsConfig(
    SourceBindingsConfig,
    Enableable,
):
    """Step-local source-binding config inheriting pipeline/plate defaults."""

    enabled: bool = False
    """Whether this step uses source-binding resolution instead of the prior step image stack."""

    def for_input_source(self, input_source: type[InputSource]) -> Self:
        """Return the source declarations active for one resolved input source."""

        if self.enabled is None:
            raise ValueError(
                "StepSourceBindingsConfig.for_input_source requires "
                "ObjectState-resolved enabled state."
            )
        return input_source.active_source_bindings(self)

    def as_shown_pipeline_and_step_pair(
        self,
        pipeline_source_bindings: SourceBindingsConfig,
        empty_step_bindings: SourceBindingsConfig,
    ) -> tuple[SourceBindingsConfig, SourceBindingsConfig]:
        del empty_step_bindings
        return pipeline_source_bindings, self


def source_bindings_defaults_to_base(
    defaults: SourceBindingsConfig,
) -> SourceBindingsConfig:
    """Return concrete source-binding defaults from eager or lazy config values."""
    return defaults.resolve_defaults()


EMPTY_SOURCE_BINDINGS = StepSourceBindingsConfig()
"""A step that binds no sources: every field at its declared default."""

register_config_section_module(__name__)

if TYPE_CHECKING:
    class LazySourceBindingsConfig(SourceBindingsConfig):
        pass

    class LazyStepSourceBindingsConfig(StepSourceBindingsConfig):
        pass
