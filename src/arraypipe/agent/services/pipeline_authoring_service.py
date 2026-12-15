"""Draft pipeline authoring through the application's callable catalog."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import count

from arraypipe.agent.dto.common import SCHEMA_VERSION, RenderedSource
from arraypipe.agent.dto.pipeline import (
    CreatePipelineRequest,
    FunctionSpecRef,
    FunctionStepAddRequest,
    FunctionStepSpec,
    PipelineRef,
    PipelineSpec,
    PipelineValidationResult,
)
from arraypipe.agent.exceptions import AgentFacingErrorMixin
from arraypipe.agent.services.config_service import ConfigService
from arraypipe.agent.services.function_catalog_service_base import FunctionCatalogServiceABC
from arraypipe.agent.services.pipeline_authoring_validation import (
    pipeline_empty_warning,
    DuplicatePipelineStepIdError,
    UnknownPipelineIdError,
    _pipeline_id,
    _step_config_kwargs,
    _step_config_patches,
    _validate_callable_kwargs,
)
from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.function_step_transport import FunctionStepTransportAuthority
from arraypipe.array_callable.invocation_contract_providers import PipelineInvocationContractProviderAuthority
from arraypipe.config.pipeline_config import PipelineConfig
from arraypipe.io.pipeline_document import (
    PipelineDocument,
    PipelineDocumentCodec,
)
from arraypipe.array_steps.function_step import FunctionStep
from arraypipe.payload.dtype_config import LazyDtypeConfig


from formbridge.contracts import AgentError
from python_introspect import JsonObject


class PipelineAuthoringService:
    """Create and render FunctionStep pipelines from nominal specs."""

    def __init__(
        self,
        function_catalog: FunctionCatalogServiceABC,
        config_service: ConfigService | None = None,
    ) -> None:
        self._function_catalog = function_catalog
        self._config_service = config_service or ConfigService()
        self._pipelines: dict[str, PipelineSpec] = {}
        self._counter = count(1)
        self._step_counter = count(1)

    def create_pipeline(
        self,
        *,
        steps: Sequence[FunctionStepSpec] = (),
        pipeline_config_id: str | None = None,
    ) -> PipelineRef:
        resolved_pipeline_config_id = (
            self._config_service.create_default("pipeline").config_id
            if pipeline_config_id is None
            else self._validate_pipeline_config_id(pipeline_config_id)
        )
        pipeline_id = f"pipeline-{next(self._counter)}"
        spec = PipelineSpec(
            schema_version=SCHEMA_VERSION,
            pipeline_id=pipeline_id,
            pipeline_config_id=resolved_pipeline_config_id,
            steps=tuple(steps),
        )
        self._pipelines[pipeline_id] = spec
        return PipelineRef.for_id(pipeline_id)

    def create_pipeline_from_request(
        self,
        request: CreatePipelineRequest,
    ) -> PipelineRef:
        return self.create_pipeline(
            pipeline_config_id=request.pipeline_config_id,
        )

    def make_step_spec(
        self,
        *,
        function_id: str,
        name: str | None = None,
        kwargs: JsonObject | None = None,
        step_id: str | None = None,
        description: str | None = None,
        enabled: bool = True,
        debug_pause: bool = False,
        step_config_overrides: Mapping[str, JsonObject] | None = None,
    ) -> FunctionStepSpec:
        if kwargs is None:
            function_kwargs = {}
        else:
            function_kwargs = dict(kwargs)
        function = FunctionSpecRef(
            function_id=function_id,
            kwargs=function_kwargs,
        )
        detail = self._function_catalog.get(function_id)
        return FunctionStepSpec(
            step_id=step_id or f"step-{next(self._step_counter)}",
            name=name or detail.entry.name,
            functions=(function,),
            description=description,
            enabled=enabled,
            debug_pause=debug_pause,
            step_config_overrides=(
                {}
                if step_config_overrides is None
                else _step_config_patches(step_config_overrides)
            ),
        )

    def for_pipeline(
        self,
        pipeline_ref: PipelineRef | str,
    ) -> BoundAuthoredPipeline:
        """Bind pipeline authoring operations to one pipeline identifier."""
        return BoundAuthoredPipeline(self, _pipeline_id(pipeline_ref))

    def add_function_step_from_request(
        self,
        request: FunctionStepAddRequest,
    ) -> PipelineSpec:
        step_spec = self.make_step_spec(
            function_id=request.function_id,
            name=request.name,
            kwargs=request.kwargs,
            step_id=request.step_id,
            description=request.description,
            enabled=request.enabled,
            debug_pause=request.debug_pause,
            step_config_overrides=request.step_config_overrides,
        )
        return self.for_pipeline(request.pipeline_id).add_step(
            step_spec,
            index=request.index,
        )

    def _validate_pipeline_config_id(
        self,
        pipeline_config_id: str,
    ) -> str:
        pipeline_config = self._config_service.resolve_ref(pipeline_config_id)
        if not isinstance(pipeline_config, PipelineConfig):
            raise TypeError(
                "pipeline_config_id must resolve to PipelineConfig; "
                f"got {type(pipeline_config).__name__}."
            )
        return pipeline_config_id

    def _to_function_step(self, step_spec: FunctionStepSpec) -> FunctionStep:
        if not step_spec.functions:
            raise ValueError(f"FunctionStepSpec {step_spec.step_id!r} has no functions")

        step_config_kwargs = _step_config_kwargs(step_spec)
        raw_dtype_config = step_config_kwargs.pop("dtype_config", LazyDtypeConfig())
        if not isinstance(raw_dtype_config, LazyDtypeConfig):
            raise TypeError(
                "dtype_config override must resolve to LazyDtypeConfig; "
                f"got {type(raw_dtype_config).__name__}."
            )
        return FunctionStep(
            func=self._function_spec(step_spec.functions),
            name=step_spec.name,
            description=step_spec.description,
            enabled=step_spec.enabled,
            debug_pause=step_spec.debug_pause,
            dtype_config=raw_dtype_config,
            **step_config_kwargs,
        )

    def _function_spec(self, refs: tuple[FunctionSpecRef, ...]):
        specs = [self._function_spec_item(ref) for ref in refs]
        if len(specs) == 1:
            return specs[0]
        return specs

    def _function_spec_item(self, ref: FunctionSpecRef):
        func = self._function_catalog.resolve(ref.function_id)
        encoded_kwargs = dict(ref.kwargs)
        _validate_callable_kwargs(ref.function_id, func, encoded_kwargs)
        contract = CallableContract.from_callable(func)
        kwargs = contract.decode_public_kwargs(encoded_kwargs)
        kwargs = PipelineInvocationContractProviderAuthority.normalize_authoring_kwargs(
            contract, kwargs,
        )
        if not kwargs:
            return func
        return (func, kwargs)


@dataclass(frozen=True, slots=True)
class BoundAuthoredPipeline:
    """Draft-pipeline operations bound to one authored pipeline identifier."""

    service: PipelineAuthoringService
    pipeline_id: str

    def spec(self) -> PipelineSpec:
        try:
            return self.service._pipelines[self.pipeline_id]
        except KeyError as exc:
            raise UnknownPipelineIdError(self.pipeline_id) from exc

    def ref(self) -> PipelineRef:
        self.spec()
        return PipelineRef.for_id(self.pipeline_id)

    def add_step(
        self,
        step_spec: FunctionStepSpec,
        *,
        index: int | None = None,
    ) -> PipelineSpec:
        current = self.spec()
        steps = list(current.steps)
        if any(step.step_id == step_spec.step_id for step in steps):
            raise DuplicatePipelineStepIdError(step_spec.step_id)
        if index is None:
            steps.append(step_spec)
        else:
            steps.insert(index, step_spec)
        updated = replace(current, steps=tuple(steps))
        self.service._pipelines[updated.pipeline_id] = updated
        return updated

    def validate(self) -> PipelineValidationResult:
        ref = self.ref()
        spec = self.spec()
        warnings = (pipeline_empty_warning(),) if not spec.steps else ()
        errors: tuple[AgentError, ...] = ()
        try:
            self.to_function_steps()
        except AgentFacingErrorMixin as exc:
            errors = (exc.to_agent_error(),)
        except (OSError, LookupError, RuntimeError, TypeError, ValueError) as exc:
            errors = (AgentError.from_exception("pipeline_invalid", exc),)
        return PipelineValidationResult(
            schema_version=SCHEMA_VERSION,
            valid=not errors,
            pipeline_ref=ref,
            errors=errors,
            warnings=warnings,
        )

    def to_function_steps(self) -> list[FunctionStep]:
        return list(self.to_pipeline_document().pipeline_steps)

    def to_pipeline_document(self) -> PipelineDocument:
        spec = self.spec()
        steps = [self.service._to_function_step(step_spec) for step_spec in spec.steps]
        normalized_steps = FunctionStepTransportAuthority.normalize_pipeline(steps)
        pipeline_config = self.service._config_service.resolve_ref(
            spec.pipeline_config_id
        )
        if not isinstance(pipeline_config, PipelineConfig):
            raise TypeError(
                "PipelineSpec.pipeline_config_id must resolve to PipelineConfig; "
                f"got {type(pipeline_config).__name__}."
            )
        return PipelineDocumentCodec.from_values(
            pipeline_config=pipeline_config,
            pipeline_steps=normalized_steps,
        )

    def render_source(
        self,
        *,
        clean: bool = True,
    ) -> RenderedSource:
        document = self.to_pipeline_document()
        return RenderedSource(
            schema_version=SCHEMA_VERSION,
            title=f"{self.pipeline_id} source",
            source=PipelineDocumentCodec.render(
                document,
                clean_mode=clean,
            ),
        )
