"""Pipeline and step-level dataset source-binding configuration."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self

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
from arraypipe.artifacts.specs import ArtifactSpecCollection
from arraypipe.axes.component_set import ComponentSet
from arraypipe.dataset_sources.source_binding_roles import ImagePlaneSource
from arraypipe.dataset_sources.imported_metadata_table import ImportedMetadataTable
from collections.abc import Mapping
from arraypipe.dataset_sources.source_binding_declarations import SourceBindingDeclarationsMixin
from arraypipe.dataset_sources.source_metadata_filters import SourceFilterClause
from arraypipe.dataset_sources.source_metadata import SourceMetadataValue
from arraypipe.dataset_sources.source_voxel_spacing import SourceVoxelSpacing
from arraypipe.dataset_sources.source_binding_plans import _SourceBindingPlanBase
from dataclasses import field
import hashlib
import json
from arraypipe.dataset_sources.source_metadata_filters import normalize_source_binding_values
from arraypipe.dataset_sources.source_matching import source_filters_match
from arraypipe.util.source_path_identity import source_path_posix
from python_introspect import to_jsonable


class _StepInputDependencyLike(Protocol):
    def uses_pipeline_start_anchors(self) -> bool: ...


class _SourceBindingContractLike(Protocol):
    @property
    def accepts_implicit_main_flow_input(self) -> bool: ...

    @property
    def artifact_inputs(self) -> ArtifactSpecCollection: ...


@global_pipeline_config(
    inherit_as_none=False,
    preview_label="SRC",
    abbreviation="src",
)
@dataclass(frozen=True)
class SourceBindingsConfig(SourceBindingDeclarationsMixin, _SourceBindingPlanBase):
    """Canonical pipeline declaration for selecting and naming dataset sources.

    Normal dataset initialization resolves these bindings over exact planes emitted
    by the image stores. Embedded partition and axis coordinates are preserved;
    an absent axis becomes ``"1"`` only when its store declares that axis absent
    or singleton. Conflicting dataset, plane, or component identities fail
    explicitly instead of being selected by a fallback.
    """

    source_filters: tuple[SourceFilterClause, ...] = ()
    image_plane_sources: tuple[ImagePlaneSource, ...] = ()
    imported_metadata_tables: tuple[ImportedMetadataTable, ...] = ()
    grouping_metadata_fields: tuple[str, ...] = ()
    source_voxel_spacing: SourceVoxelSpacing = field(default_factory=SourceVoxelSpacing)
    def __post_init__(self) -> None:
        self._normalize_source_bindings_fields()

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

    """Filters limiting the source universe before named bindings are resolved."""

    """Exact image-plane source records available for source-binding resolution."""

    """External metadata tables joined to source records before matching."""

    """Metadata field names used to partition matched sources into execution groups."""

    """Source-pixel spacing in z/y/x array order (or y/x for 2D).

    Configured values use micrometers by default. External importers may retain
    dimensionless relative spacing explicitly; that does not calibrate physical
    measurements. Omit values when unknown. Anisotropic coordinates are valid,
    but scalar physical-pixel-size functions require isotropic X/Y calibration.
    """

    def _normalize_source_bindings_fields(self) -> None:
        self._normalize_common_fields()
        source_filters = object.__getattribute__(self, "source_filters")
        if source_filters is not None:
            source_filters = normalize_source_binding_values(
                "SourceBindingsConfig.source_filters",
                source_filters,
                SourceFilterClause,
            )
        bindings = object.__getattribute__(self, "bindings")
        if bindings is not None:
            bindings = normalize_source_binding_values(
                f"{type(self).__name__}.bindings",
                bindings,
                NamedSourceBinding,
            )
            bindings = tuple(
                replace(
                    binding,
                    selector=replace(
                        binding.selector,
                        metadata=tuple(
                            replace(
                                selector,
                                value=self.coerce_metadata_scalar(
                                    selector.field,
                                    selector.value,
                                ),
                            )
                            for selector in binding.selector.metadata
                        ),
                    ),
                )
                for binding in bindings
            )
        seen_aliases: set[str] = set()
        if bindings is not None:
            for binding in bindings:
                if binding.alias in seen_aliases:
                    raise ValueError(
                        f"{type(self).__name__}.bindings contains duplicate alias "
                        f"{binding.alias!r}."
                    )
                seen_aliases.add(binding.alias)
        object.__setattr__(self, "source_filters", source_filters)
        object.__setattr__(self, "bindings", bindings)
        image_plane_sources = object.__getattribute__(self, "image_plane_sources")
        if image_plane_sources is not None:
            image_plane_sources = normalize_source_binding_values(
                f"{type(self).__name__}.image_plane_sources",
                image_plane_sources,
                ImagePlaneSource,
            )
        object.__setattr__(self, "image_plane_sources", image_plane_sources)

        imported_metadata_tables = object.__getattribute__(
            self,
            "imported_metadata_tables",
        )
        if imported_metadata_tables is not None:
            imported_metadata_tables = normalize_source_binding_values(
                f"{type(self).__name__}.imported_metadata_tables",
                imported_metadata_tables,
                ImportedMetadataTable,
            )
        object.__setattr__(
            self,
            "imported_metadata_tables",
            imported_metadata_tables,
        )

        source_stack_components = object.__getattribute__(
            self,
            "source_stack_components",
        )
        if source_stack_components is not None:
            source_stack_components = ComponentSet.collect(
                source_stack_components
            ).as_tuple()
        object.__setattr__(
            self,
            "source_stack_components",
            source_stack_components,
        )

        grouping_metadata_fields = object.__getattribute__(
            self,
            "grouping_metadata_fields",
        )
        if grouping_metadata_fields is not None:
            grouping_metadata_fields = tuple(
                str(value).strip() for value in grouping_metadata_fields
            )
            if any(not value for value in grouping_metadata_fields):
                raise ValueError(
                    f"{type(self).__name__}.grouping_metadata_fields cannot contain "
                    "empty names."
                )
            grouping_metadata_fields = tuple(dict.fromkeys(grouping_metadata_fields))
        object.__setattr__(self, "grouping_metadata_fields", grouping_metadata_fields)

        source_voxel_spacing = object.__getattribute__(self, "source_voxel_spacing")
        if source_voxel_spacing is not None and not isinstance(
            source_voxel_spacing,
            SourceVoxelSpacing,
        ):
            raise TypeError(
                f"{type(self).__name__}.source_voxel_spacing must be "
                "SourceVoxelSpacing."
            )

    @property
    def has_primary_content(self) -> bool:
        return bool(self.binding_declarations or self.image_plane_sources)

    @property
    def source_filter_declarations(self) -> tuple[SourceFilterClause, ...]:
        """Source filters explicitly declared on this plan."""
        return tuple(self.source_filters or ())

    def source_path_filters_match(self, identities: tuple[str, ...]) -> bool:
        """Match the declared source universe against physical path identities."""
        return any(
            source_filters_match(identity, self.source_filter_declarations)
            for identity in identities
        )

    def discovery_path_matches(self, root: Path, path: Path) -> bool:
        """Apply known physical-path selections before decoding a source store.

        Metadata and component selectors still belong to plane projection. An
        unrestricted binding keeps discovery unrestricted, not just the first
        filtered alias. All matching uses the existing source-filter owners.
        """
        root = root.resolve(strict=False)
        resolved = path.resolve(strict=False)
        identities: tuple[str, ...] = (source_path_posix(resolved),)
        if root.is_file():
            identities = (resolved.name, *identities)
        elif resolved.is_relative_to(root):
            identities = (source_path_posix(resolved.relative_to(root)), *identities)
        if not self.source_path_filters_match(identities):
            return False
        return not self.binding_declarations or any(
            binding.physical_path_matches(root, resolved, identities)
            for binding in self.binding_declarations
        )

    def declaration_identity(self) -> str:
        """Return a stable identity for this complete source declaration."""
        declaration = to_jsonable(self)
        if not isinstance(declaration, Mapping):
            raise TypeError(
                "SourceBindingsConfig serialization must produce a mapping, got "
                f"{type(declaration).__name__}."
            )
        canonical = json.dumps(declaration, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def coerce_metadata(
        self,
        metadata: SourceMetadataMapping,
    ) -> dict[str, SourceMetadataValue]:
        """Apply declared field dtypes without changing metadata structure."""
        return {
            str(field_name): (
                {
                    str(nested_name): self.coerce_metadata_scalar(
                        str(nested_name),
                        nested_value,
                    )
                    for nested_name, nested_value in value.items()
                }
                if isinstance(value, Mapping)
                else self.coerce_metadata_scalar(str(field_name), value)
            )
            for field_name, value in metadata.items()
        }

    def metadata_fields_for_literal_types(
        self, field_types: Mapping[str, type[object] | None]
    ) -> tuple[FieldSpec, ...]:
        """Overlay this declaration on one admitted cohort's literal schema."""
        declared_fields = tuple(self.metadata_fields or ())
        excluded_names = frozenset(
            join.imported_metadata_field
            for table in self.imported_metadata_tables
            for join in table.joins
        )
        declared_names = frozenset(field_item.name for field_item in declared_fields)
        realized_fields = FieldSpec.from_literal_types(
            field_types,
            excluded_names=declared_names | excluded_names,
        )
        return FieldSpec.merge_exact(
            (declared_fields, realized_fields),
            context=f"{type(self).__name__} realized metadata fields",
        )

    def compiled_plan_for_map(
        self,
        *,
        realized_source_metadata: Iterable[SourceMetadataMapping] | None = None,
    ) -> CompiledSourceBindingPlan:
        """Freeze declarations into a compiled plan, or return an empty plan when undeclared."""
        if not self.binding_declarations:
            return CompiledSourceBindingPlan()
        return self.compiled_plan(realized_source_metadata=realized_source_metadata)

    def compiled_plan_for_contracts(
        self,
        contracts: Iterable[_SourceBindingContractLike],
        main_input_dependency: _StepInputDependencyLike,
        available_artifacts: ArtifactSpecCollection,
    ) -> CompiledSourceBindingPlan:
        """Compile only the bindings the step's callables consume."""
        contract_tuple = tuple(contracts)
        implicit_specs = (
            tuple(binding.input_spec() for binding in self.primary_plane_bindings)
            if main_input_dependency.uses_pipeline_start_anchors()
            and any(
                contract.accepts_implicit_main_flow_input
                for contract in contract_tuple
            )
            else ()
        )
        source_specs = tuple(
            dict.fromkeys(
                (
                    *implicit_specs,
                    *(
                        spec
                        for contract in contract_tuple
                        for spec in contract.artifact_inputs
                        if self.declares_artifact_ref(spec.ref())
                        or available_artifacts.by_name_and_artifact_type(
                            spec.name, spec.artifact_type
                        )
                        is not None
                    ),
                )
            )
        )
        bindings = (
            self.bindings_for_artifact_specs(source_specs, available_artifacts)
            if source_specs
            else ()
        )
        if not bindings:
            return CompiledSourceBindingPlan()
        return self.compiled_plan(selected_bindings=bindings)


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
