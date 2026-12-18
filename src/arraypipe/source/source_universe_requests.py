from __future__ import annotations

from arraypipe.source.source_binding_payload import project_step_input_payload

from arraypipe.source.source_workspace_projection_cache import WorkspaceSourceProjections

from arraypipe.payload.runtime_source_binding_cache import (
    RuntimeSourceBindingContextCache,
    SourceFileUniverse,
    SourceUniverseRuntimeState,
)

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Mapping, Sequence

from arraypipe.array_pipeline.compiled_step_plan import CompiledStepPlan
from arraypipe.payload.runtime_image_loading import ImagePayloadSourceMetadataContext
from arraypipe.payload.runtime_plane_projection import as_runtime_value
from arraypipe.payload.runtime_image_values import ImagePayload, stack_image_payloads
from arraypipe.payload.runtime_plane_projection import RuntimeSlicePlaneAxis
from arraypipe.source.source_binding_matched_image_set import SourceBindingMatchedImageSet
from arraypipe.dataset_sources.source_bindings import (
    FromPipelineStart,
    FromStepInput,
    NamedSourceBinding,
    SourceBindingOrigin,
)
from arraypipe.source.source_image_identity import SourceImageIdentity
from arraypipe.source.source_image_provenance import SourceImageProvenance
from arraypipe.dataset_sources.source_metadata import SourceMetadataMapping
from arraypipe.source.source_pattern_resolution import SourcePatternResolutionContext
from arraypipe.source.source_workspace_projection import VirtualWorkspaceSourceProjection
from arraypipe.array_steps.function_io import get_all_image_paths
from metaclass_registry import AutoRegisterMeta

from polystore.constants import Backend




@dataclass(frozen=True)
class SourceUniverseRequest(metaclass=AutoRegisterMeta):
    """Plan-artifact request for source-binding runtime universe resolution."""

    __registry_key__ = "origin"
    __skip_if_no_key__ = True

    origin: ClassVar[type[SourceBindingOrigin] | None] = None
    """The binding origin whose source universe this request resolves."""
    context: ExecutingContext
    plan: CompiledStepPlan
    matching_files: tuple[str, ...]
    source_backend: Backend
    source_projection: VirtualWorkspaceSourceProjection | None

    @classmethod
    def from_context(
        cls,
        *,
        context: ExecutingContext,
        plan: CompiledStepPlan,
        matching_files: Sequence[str],
        source_projection: VirtualWorkspaceSourceProjection | None,
    ) -> SourceUniverseRequest:
        if not isinstance(plan, CompiledStepPlan):
            raise TypeError(
                "SourceUniverseRequest requires CompiledStepPlan, got "
                f"{type(plan).__name__}."
            )
        plan.require_function_execution_ready()
        source_backend = Backend(
            context.source_handler.get_primary_backend(
                context.input_dir,
                context.filemanager,
            )
        )
        return cls(
            context=context,
            plan=plan,
            matching_files=tuple(matching_files),
            source_backend=source_backend,
            source_projection=source_projection,
        )

    @classmethod
    def source_artifact_payload(
        cls, request: RuntimeAdapterRequest, binding: NamedSourceBinding,
    ) -> object:
        """Resolve original source pixels in this origin's workspace universe."""

        ref = binding.input_spec().ref()
        source_payload = request.source_payload
        source_provenance = (
            None
            if source_payload is None
            else as_runtime_value(source_payload).image_metadata.source_provenance
        )
        if source_provenance is not None and not source_provenance.has_values:
            raise ValueError(
                f"Source-bound artifact {ref!r} requires main-flow source provenance."
            )

        projection = WorkspaceSourceProjections.for_context(request.context).projection_if_available(
            axis_id=request.axis_scope.axis_id,
        )
        if projection is None:
            raise ValueError(
                f"Source-bound artifact {ref!r} requires a virtual-workspace "
                "source projection."
            )
        source_context = (
            RuntimeSourceBindingContextCache.for_context(request.context).source_pattern_context(
                parser=request.context.source_handler.parser,
                projection=projection,
                metadata_rules=request.source_binding_plan.metadata_rules,
            )
        )
        matched_set = SourceBindingMatchedImageSet.from_plan(
            bindings=request.source_binding_plan.binding_declarations,
            match_plan=request.source_binding_plan.match_plan,
            source_context=source_context,
            identity_policy=request.context.source_image_set_identity_policy,
        )
        source_universe = tuple(
            dict.fromkeys(
                source_path
                for declared_binding in request.source_binding_plan.binding_declarations
                for source_path in projection.files_for_projection_role(
                    declared_binding.projection_role,
                    axis_id=request.axis_scope.axis_id,
                )
            )
        )
        members = matched_set.members_for_binding(
            binding,
            anchor_provenance=(
                source_provenance
                if source_provenance is not None
                else SourceImageProvenance()
            ),
            source_universe=source_universe,
        )
        if not members:
            raise ValueError(
                f"Source-bound artifact {ref!r} resolved no workspace members."
            )

        projected_payloads = projection.load_binding_payloads(
            members, binding=binding, filemanager=request.context.filemanager,
        )
        payload = (
            projected_payloads[0]
            if len(projected_payloads) == 1
            and projected_payloads[0].metadata.persists_whole_image()
            else stack_image_payloads(
                projected_payloads,
                metadata_mode=RuntimeSlicePlaneAxis,
            )
        )
        return cls.admit_source_artifact_cohort(
            payload,
            source_binding_plan=request.source_binding_plan,
            member_count=len(members),
        )

    @staticmethod
    def admit_source_artifact_cohort(
        payload: RuntimeArrayData,
        *,
        source_binding_plan: CompiledSourceBindingPlan,
        member_count: int,
    ) -> RuntimeArrayData:
        """Admit original source pixels with their declared cohort domain.

        A scalar source member still owns a singleton runtime axis. An already
        assembled runtime cohort retains its held pixels, while an explicitly
        whole-image source retains its intrinsic spatial dimensions.
        """
        metadata = payload.metadata
        if not metadata.persists_whole_image():
            payload = metadata.plane_axis.admit_scalar_cohort_payload(
                payload, member_count, stack_image_payloads
            )
            metadata = payload.metadata
        domain = source_binding_plan.source_spatial_domain.with_source_cohort(
            metadata.source_spatial_domain, depth=member_count,
        )
        return metadata.replace_fields(source_spatial_domain=domain).attach_to(payload)

    @classmethod
    def for_binding(cls, binding: NamedSourceBinding) -> type[SourceUniverseRequest]:
        """Select the already registered owner of a binding's origin."""
        return cls.__registry__[binding.origin]

    def runtime_universe_state(self) -> SourceUniverseRuntimeState:
        """Return cached source-universe state for this request."""
        cache = RuntimeSourceBindingContextCache.for_context(self.context)
        cached = cache.runtime_universe_state(
            plan=self.plan,
            matching_files=self.matching_files,
            source_backend=self.source_backend,
            source_projection=self.source_projection,
        )
        if cached is not None:
            return cached
        return cache.store_runtime_universe_state(
            SourceUniverseRequest.runtime_state(self),
            plan=self.plan,
            matching_files=self.matching_files,
            source_backend=self.source_backend,
            source_projection=self.source_projection,
        )

    @classmethod
    def registered_request_types(cls) -> tuple[type[SourceUniverseRequest], ...]:
        """Return registered concrete runtime plan request classes."""
        request_types: list[type[SourceUniverseRequest]] = []
        for request_type in cls.__registry__.values():
            if issubclass(request_type, cls) and request_type not in request_types:
                request_types.append(request_type)
        return tuple(request_types)

    @classmethod
    def from_request(
        cls,
        request: SourceUniverseRequest,
    ) -> SourceUniverseRequest:
        """Build a registered source-universe role from its parent request."""
        return cls(
            context=request.context,
            plan=request.plan,
            matching_files=request.matching_files,
            source_backend=request.source_backend,
            source_projection=request.source_projection,
        )

    @classmethod
    def runtime_state(
        cls,
        request: SourceUniverseRequest,
    ) -> SourceUniverseRuntimeState:
        """Resolve every registered source-universe request into runtime state."""
        state = SourceUniverseRuntimeState()
        for request_type in cls.registered_request_types():
            universe_request = request_type.from_request(request)
            universe = universe_request.source_universe()
            state = universe_request.contribute_runtime_state(state, universe)
        return state

    def source_universe(self) -> SourceFileUniverse:
        """Resolve current-axis files through their declared source backend."""
        return SourceFileUniverse(
            files=self._source_universe_files(),
            backend=self.source_backend,
        )

    def contribute_runtime_state(
        self,
        state: SourceUniverseRuntimeState,
        universe: SourceFileUniverse,
    ) -> SourceUniverseRuntimeState:
        """Contribute resolved metadata to runtime state."""
        return state.with_source_metadata(self.source_metadata_by_universe(universe))

    @property
    def requires_step_input_selector_resolution(self) -> bool:
        return self.plan.source_universe_plan.requires_step_input_selector_resolution

    def _source_universe_files(self) -> tuple[str, ...]:
        if (
            self.source_backend is Backend.VIRTUAL_WORKSPACE
            and self.source_projection is not None
        ):
            return self.source_projection.pipeline_start_files(
                axis_id=self.plan.axis_id,
            )
        return self.axis_files()

    @property
    def uses_pipeline_start_binding_origin(self) -> bool:
        return self.plan.source_universe_plan.uses_pipeline_start_binding_origin

    @property
    def source_metadata_by_path(self) -> Mapping[str, SourceMetadataMapping]:
        projection = self.source_projection
        if projection is None:
            return MappingProxyType({})
        return projection.source_metadata_by_path

    def source_context(self) -> SourcePatternResolutionContext:
        metadata_rules = self.plan.source_binding_plan.metadata_rules
        if self.source_projection is not None:
            return RuntimeSourceBindingContextCache.for_context(self.context).source_pattern_context(
                parser=self.context.source_handler.parser,
                projection=self.source_projection,
                metadata_rules=metadata_rules,
            )
        return SourcePatternResolutionContext.from_sources(
            parser=self.context.source_handler.parser,
            source_paths_by_virtual_path={},
            metadata_rules=metadata_rules,
        )

    def source_metadata_by_universe(
        self,
        universe: SourceFileUniverse,
    ) -> Mapping[str, SourceMetadataMapping]:
        if self.source_projection is not None:
            return self.source_projection.source_metadata_by_path
        return self.source_context().source_metadata_by_paths(universe.files)

    def require_source_projection(self) -> VirtualWorkspaceSourceProjection:
        projection = self.source_projection
        if projection is None:
            raise RuntimeError(
                "Virtual workspace source universe requires projection metadata."
            )
        return projection

    def axis_files(self) -> tuple[str, ...]:
        return tuple(
            get_all_image_paths(
                input_dir=self.context.input_dir,
                axis_id=self.plan.axis_id,
                backend=self.source_backend.value,
                filemanager=self.context.filemanager,
                source_handler=self.context.source_handler,
            )
        )


@dataclass(frozen=True)
class StepInputSourceUniverseRequest(SourceUniverseRequest):
    """Request for the source universe represented by the current step input."""

    origin = FromStepInput

    @classmethod
    def source_artifact_payload(
        cls, request: RuntimeAdapterRequest, binding: NamedSourceBinding,
    ) -> object:
        """Resolve primary planes from current pixels; companions from source."""
        if not binding.requires_current_pixels:
            return SourceUniverseRequest.source_artifact_payload(request, binding)
        return project_step_input_payload(binding, 
            request.require_source_payload(binding.alias)
        )

    def source_universe(self) -> SourceFileUniverse:
        """Expand source selectors; otherwise retain the selected pattern files."""
        if not self.requires_step_input_selector_resolution:
            return SourceFileUniverse(self.matching_files, self.source_backend)
        return SourceUniverseRequest.source_universe(self)

    def contribute_runtime_state(
        self,
        state: SourceUniverseRuntimeState,
        universe: SourceFileUniverse,
    ) -> SourceUniverseRuntimeState:
        state = replace(
            state,
            load_universe=state.load_universe or universe,
        )
        return SourceUniverseRequest.contribute_runtime_state(self, state, universe)


@dataclass(frozen=True)
class PipelineStartSourceUniverseRequest(SourceUniverseRequest):
    """Request for the source universe represented by the pipeline start."""

    origin = FromPipelineStart

    def contribute_runtime_state(
        self,
        state: SourceUniverseRuntimeState,
        universe: SourceFileUniverse,
    ) -> SourceUniverseRuntimeState:
        load_universe = self.load_universe()
        state = replace(
            state,
            load_universe=(
                state.load_universe if load_universe is None else load_universe
            ),
        )
        return SourceUniverseRequest.contribute_runtime_state(self, state, universe)

    def load_universe(self) -> SourceFileUniverse | None:
        projection = self.source_projection
        if projection is None:
            return None
        if not self.uses_pipeline_start_binding_origin:
            return None
        return SourceFileUniverse(
            files=projection.pipeline_start_files(axis_id=self.plan.axis_id),
            backend=self.source_backend,
        )
