"""Runtime ABI resolution, parameter binding, and validation mixin for CallableContract."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import inspect
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol, get_args

from arraybridge import MemoryType
from python_introspect import (
    coerce_enum_member,
    declared_enum_type,
    enum_member_type,
    is_union_type,
    resolve_annotated,
    validate_annotation_value,
)

from arraypipe.artifacts.plans import ArtifactSpecRef
from arraypipe.artifacts.specs import ArtifactSpec, ArtifactSpecCollection
from arraypipe.array_callable.callable_declaration_values import (
    CallableDeclaration,
    CallableNamespace,
    ProcessingContractBase,
)
from arraypipe.payload.aligned_image_payload import ImagePayloadConsumption
from arraypipe.callable.callable_declarations import (
    CallableContractRuntimeCache,
    OptionalModuleCallableNameFields,
)
from arraypipe.callable.callable_declared_fields import _is_function_reference
from arraypipe.callable.callable_request_binding import CallableSignature
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute
from arraypipe.config.pipeline_config import runtime_config_parameter
from arraypipe.context.runtime_values import ExecutionScopedValue
from arraypipe.payload.runtime_plane_projection import owned_runtime_value
from arraypipe.util.vfs_protocol import DatasetPathDeclaration
from arraypipe.pipeline.annotation_checks import special_input_parameter_accepts_sequence
from arraypipe.util.artifact_key_selection import ArtifactPlanKeySelector


class _DeclaredPathResolverLike(Protocol):
    def resolve(
        self,
        value: str | Path,
        declaration: DatasetPathDeclaration,
        *,
        owner: str,
    ) -> object: ...


def _resolve_declared_callable(func: Any) -> Callable[..., object]:
    """Resolve one callable declaration without applying runtime adapters."""
    if _is_function_reference(func):
        return func.resolve()
    if callable(func):
        return func
    raise TypeError(f"Invalid callable contract function: {func}")


def _callable_namespace(func: Any) -> CallableNamespace:
    """Return the readable metadata namespace for a callable-like object."""
    if _is_function_reference(func):
        return func.declaration.as_namespace()
    return vars(func)


def _nominal_argument_types(annotation: object) -> tuple[type, ...]:
    annotation = resolve_annotated(annotation)
    if is_union_type(annotation):
        return tuple(
            argument_type
            for member in get_args(annotation)
            for argument_type in _nominal_argument_types(member)
        )
    return (
        (annotation,)
        if annotation is not Any and isinstance(annotation, type)
        else ()
    )


@dataclass(frozen=True, kw_only=True)
class CallableContractRuntimeMixin(
    OptionalModuleCallableNameFields,
    CallableDeclaration,
    ArtifactPlanKeySelector,
):
    """Parameter-binding, path resolution, signature, and ABI validation for CallableContract."""

    func: Any
    runtime_batch_executors: Mapping[Any, Callable[..., Any]] | None = None

    @property
    @abstractmethod
    def main_flow_supplies_primary_image(self) -> bool:
        """Whether the runtime passes main-flow pixels as the primary argument."""

    @abstractmethod
    def resolve_canonical_raw_callable(self) -> Callable[..., object]:
        """Return the declaration-owned callable whose signature defines behavior."""

    @abstractmethod
    def resolve_signature(
        self, raw_callable: Callable[..., object]
    ) -> inspect.Signature:
        """Resolve the semantic ABI once after declaration preparation."""

    @property
    @abstractmethod
    def canonical_parameter_annotations(self) -> Mapping[str, object]:
        """Derive annotations from the original semantic signature owner."""

    @property
    def output_group_scope_sources(self) -> tuple[ArtifactSpecRef, ...]:
        """Return exact input identities owning declared output group scopes."""
        return tuple(
            dict.fromkeys(
                source_ref
                for output_spec in self.artifact_outputs
                for source_ref in output_spec.group_scope_sources()
            )
        )

    @property
    def group_scope_inputs(self) -> ArtifactSpecCollection:
        """Return inputs whose declared relations own this invocation's group scope."""
        input_specs = self.artifact_inputs
        source_refs = self.output_group_scope_sources
        if not source_refs:
            return input_specs
        sources = ArtifactSpecCollection(
            tuple(
                source_spec
                for source_ref in source_refs
                for source_spec in (input_specs.by_ref(source_ref),)
                if source_spec is not None
            )
        )
        missing = tuple(
            source_ref
            for source_ref in source_refs
            if input_specs.by_ref(source_ref) is None
        )
        if missing:
            raise ValueError(
                f"Callable {self.function_name!r} output group-scope relations "
                f"reference undeclared inputs {missing!r}."
            )
        return sources

    @property
    def lifecycle_anchor_owner_inputs(self) -> ArtifactSpecCollection:
        """Inputs whose stored values, not main-flow anchors, drive invocation.

        A callable fed main-flow pixels runs once per main-flow anchor; its
        undeclared artifact inputs are context for that anchor. A declared
        group-lineage relation still names its owning inputs.
        """
        if self.main_flow_supplies_primary_image and not self.output_group_scope_sources:
            return ArtifactSpecCollection(())
        return self.group_scope_inputs

    def preserves_input_main_flow(self) -> bool:
        """Return whether declared artifact outputs leave main flow unchanged."""
        return self.artifact_output_policy.preserves_input_main_flow(self)

    @property
    def invocation_domain_inputs(self) -> ArtifactSpecCollection:
        """Derive carrier inputs through the declared adapter's nominal owner."""
        adapter = self.runtime_adapter
        return (
            self.group_scope_inputs
            if adapter is None
            else adapter.invocation_domain_inputs(self)
        )

    @property
    def config_bound_parameters(self) -> tuple[inspect.Parameter, ...]:
        """PipelineConfig-owned parameters declared by the callable signature."""
        signature = self.canonical_signature
        return tuple(
            normalized
            for parameter in signature.parameters.values()
            for normalized in (runtime_config_parameter(parameter),)
            if normalized is not None
        )

    @property
    def config_bound_parameter_names(self) -> tuple[str, ...]:
        """Names of config values supplied by the compiled step scope."""
        return tuple(parameter.name for parameter in self.config_bound_parameters)

    @property
    def overridable_runtime_parameter_names(self) -> frozenset[str]:
        """Runtime settings that authoring may override on a function occurrence.

        Config bindings consume explicit values before public-ABI validation;
        semantic controls remain executable kwargs. Neither is an injected
        runtime object, even when the default form hides its parameter.
        """
        return frozenset(self.config_bound_parameter_names).union(
            parameter.require_parameter_name()
            for parameter in self.runtime_bound_parameter_types
            if parameter.is_semantic_control
        )

    @property
    def runtime_owned_parameter_names(self) -> frozenset[str]:
        """Parameters supplied by compiled artifact, config, or runtime state."""
        names = {
            *self.artifact_input_parameter_names,
            *self.runtime_bound_parameter_names,
            *self.config_bound_parameter_names,
        }
        if self.runtime_context_parameter is not None:
            names.add(self.runtime_context_parameter)
        if self.runtime_adapter is not None:
            names.add(self.runtime_adapter.require_parameter_name())
        return frozenset(names)

    @property
    def declared_path_parameters(self) -> Mapping[str, DatasetPathDeclaration]:
        """Plate-relative path declarations owned by the semantic ABI."""
        return CallableSignature.from_signature(
            self.canonical_signature
        ).declared_path_parameters

    def declared_path_values(
        self,
        kwargs: Mapping[str, object],
    ) -> Mapping[str, tuple[DatasetPathDeclaration, object]]:
        """Return authored or signature-default values for declared paths."""
        signature = self.canonical_signature
        values: dict[str, tuple[DatasetPathDeclaration, object]] = {}
        for parameter_name, declaration in self.declared_path_parameters.items():
            value = kwargs.get(parameter_name, signature.parameters[parameter_name].default)
            if parameter_name not in kwargs and value is inspect.Parameter.empty:
                continue
            if value is not None:
                values[parameter_name] = (declaration, value)
        return MappingProxyType(values)

    def resolve_declared_paths(
        self,
        kwargs: Mapping[str, object],
        resolver: _DeclaredPathResolverLike,
    ) -> dict[str, object]:
        """Resolve only explicitly declared public path arguments."""
        resolved = dict(kwargs)
        for parameter_name, (declaration, value) in self.declared_path_values(
            kwargs
        ).items():
            if not isinstance(value, (str, Path)):
                raise TypeError(
                    f"Callable {self.function_name!r} path parameter "
                    f"{parameter_name!r} requires str or Path, got "
                    f"{type(value).__name__}."
                )
            resolved[parameter_name] = resolver.resolve(
                value,
                declaration,
                owner=f"callable {self.function_name}.{parameter_name}",
            )
        return resolved

    def require_processing_contract(self) -> type[ProcessingContractBase]:
        """Return the declared processing contract or fail at the contract boundary."""
        processing_contract = self.processing_contract
        if processing_contract is None:
            raise TypeError(
                f"Callable {self.function_name!r} must declare a ProcessingContract."
            )
        return processing_contract

    def runtime_main_flow_call_argument(self, source_payload: Any) -> Any:
        """Project this callable's ABI without discarding an adapter's context."""
        if self.runtime_adapter is not None:
            return source_payload
        return self.raw_main_flow_call_argument(source_payload)

    def raw_main_flow_call_argument(self, source_payload: Any) -> Any:
        """Pass the main-flow value as the primary parameter declares it.

        A bare array enters the payload family here; a parameter that does not
        declare the payload's type receives the payload's array.
        """
        signature = self.canonical_signature
        primary_name = self.primary_input_name(signature.parameters)
        annotation = (
            None if primary_name is None else signature.parameters[primary_name].annotation
        )
        if (
            annotation is inspect.Parameter.empty
            and self.image_payload_consumption is ImagePayloadConsumption.COMPOSED
        ):
            return source_payload
        source_payload = owned_runtime_value(source_payload)
        return (
            source_payload
            if any(
                isinstance(source_payload, argument_type)
                for argument_type in _nominal_argument_types(annotation)
            )
            else source_payload.array_data
        )

    def main_flow_call_argument(self, source_payload: Any) -> Any:
        """Let the processing declaration retain context needed before raw calls."""
        return self.require_processing_contract().main_flow_call_argument(
            self,
            source_payload,
        )

    def record_collapsed_group(
        self,
        collapsed_groups: set[int],
        group_index: int,
    ) -> None:
        """Mark ``group_index`` collapsed if this callable's contract reduces the stack axis."""
        if self.processing_contract is not None:
            self.processing_contract.record_collapsed_group(
                collapsed_groups,
                group_index,
            )

    def advance_stack_availability(
        self,
        stack_available: bool,
        collapsed_by: Any,
        invocation: Any,
    ) -> tuple[bool, Any]:
        """Advance stack availability state across one invocation."""
        if self.processing_contract is None:
            return stack_available, collapsed_by
        return self.processing_contract.advance_stack_availability(
            stack_available,
            collapsed_by,
            invocation,
            preserves_main_flow=self.preserves_input_main_flow(),
        )

    @property
    def artifact_specs(self) -> ArtifactSpecCollection:
        """All artifact specs declared by this callable, each output once."""
        repeated_slots = frozenset(self.repeated_return_slots)
        return ArtifactSpecCollection(
            (
                *self.artifact_inputs,
                *(
                    spec
                    for position, spec in enumerate(self.artifact_outputs)
                    if position not in repeated_slots
                ),
            )
        )

    @property
    def primary_input_parameter_name(self) -> str | None:
        """FunctionStep input payload parameter declared by callable signature."""
        signature = self.canonical_signature
        return self.primary_input_name(signature.parameters)

    @property
    def accepts_implicit_main_flow_input(self) -> bool:
        """Whether the callable accepts its primary input from unnamed main flow."""
        primary_input = self.primary_input_parameter_name
        return (
            primary_input is not None
            and primary_input not in self.runtime_owned_parameter_names
        )

    def runtime_batch_executor(
        self,
        domain: object,
    ) -> Callable[..., Any] | None:
        """Return the declared runtime batch executor for one domain."""
        if self.runtime_batch_executors is None:
            return None
        return self.runtime_batch_executors.get(domain)

    def require_memory_types(
        self, *, callable_label: str | None = None
    ) -> tuple[str, str]:
        """Admit both declared memory domains before runtime conversion."""
        if self.input_memory_type is None or self.output_memory_type is None:
            raise ValueError(
                f"Callable {self.function_name!r} is missing memory types."
            )
        valid_types = frozenset(memory_type.value for memory_type in MemoryType)
        if (
            self.input_memory_type not in valid_types
            or self.output_memory_type not in valid_types
        ):
            raise ValueError(
                f"Function '{callable_label or self.function_name}' has invalid "
                f"memory types: {self.input_memory_type}/{self.output_memory_type}. "
                f"Valid: {', '.join(sorted(valid_types))}"
            )
        return self.input_memory_type, self.output_memory_type

    def require_execution_memory_type(
        self, *, step_name: str | None = None
    ) -> MemoryType | None:
        """Admit the declared execution framework with its callable context."""
        declaration = self.execution_memory_type
        if declaration is None:
            return None
        valid_types = frozenset(memory_type.value for memory_type in MemoryType)
        if declaration not in valid_types:
            step_context = "" if step_name is None else f" in step {step_name!r}"
            raise ValueError(
                f"Callable {self.function_name!r}{step_context} "
                f"declares invalid execution memory type {declaration!r}; "
                f"valid memory types are {', '.join(sorted(valid_types))}."
            )
        return MemoryType(declaration)

    def resolve_runtime_callable(self) -> Callable[..., object]:
        """Return the executable callable for this contract."""
        cache = CallableContractRuntimeCache.process_cache()
        with CallableContractRuntimeCache.resolution_lock:
            cached = cache.get_bound(self)
        if cached is not None:
            return cached
        resolved = _resolve_declared_callable(self.func)
        runtime_adapter = self.runtime_adapter
        if runtime_adapter is not None:
            resolved = runtime_adapter.executable_callable(resolved, self)
        with CallableContractRuntimeCache.resolution_lock:
            cache.put_bound(self, resolved)
        return resolved

    def resolve_raw_runtime_callable(self) -> Callable[..., object]:
        """Remove runtime wrappers without crossing a semantic request binding."""
        canonical = self.resolve_canonical_raw_callable()
        if self.request_binding is None:
            return inspect.unwrap(canonical)

        binding_key = FunctionContractAttribute.callable_request_binding

        def is_request_boundary(candidate: Callable[..., object]) -> bool:
            namespace = _callable_namespace(candidate)
            if binding_key not in namespace:
                return False
            wrapped = namespace.get("__wrapped__")
            return not callable(wrapped) or binding_key not in _callable_namespace(
                wrapped
            )

        resolved = inspect.unwrap(canonical, stop=is_request_boundary)
        if binding_key not in _callable_namespace(resolved):
            raise RuntimeError(
                f"Callable {self.function_name!r} declares a request binding, but "
                "its canonical raw callable has no request-binding boundary."
            )
        return resolved

    @property
    def canonical_signature(self) -> inspect.Signature:
        """The prepared semantic signature; unprepared authoring resolves it live."""
        if self.prepared_canonical_signature is not None:
            return self.prepared_canonical_signature
        return self.resolve_signature(self.resolve_canonical_raw_callable())

    @property
    def raw_runtime_signature(self) -> inspect.Signature:
        """The distinct raw execution signature, or the shared canonical one."""
        if self.prepared_runtime_signature is not None:
            return self.prepared_runtime_signature
        if self.prepared_canonical_signature is not None:
            return self.prepared_canonical_signature
        return self.resolve_signature(self.resolve_raw_runtime_callable())

    def decode_public_kwargs(self, kwargs: Mapping[str, object]) -> dict[str, object]:
        """Descend declared scalar enums at authoring, before source projection."""
        decoded = dict(kwargs)
        for name, annotation in self.canonical_parameter_annotations.items():
            if name not in kwargs or enum_member_type(resolve_annotated(annotation)) is None:
                continue
            value = kwargs[name]
            decoded[name] = value if value is None else coerce_enum_member(annotation, value)
            validate_annotation_value(
                annotation,
                decoded[name],
                path=f"{self.function_name}.{name}",
            )
        return decoded

    def validate_public_kwargs(
        self,
        kwargs: Mapping,
        *,
        runtime_loaded_artifact_parameter_names: Iterable[str] = (),
    ) -> tuple[tuple[object, object], ...]:
        """Validate behavior kwargs against the canonical raw callable ABI."""
        if not isinstance(kwargs, Mapping):
            raise TypeError(
                "CallableContract.validate_public_kwargs requires a mapping."
            )
        signature = self.canonical_signature
        runtime_owned_value = object()
        call_kwargs = dict(kwargs)
        runtime_loaded_parameters = frozenset(runtime_loaded_artifact_parameter_names)

        def bind_runtime_owned(parameter_name: str) -> None:
            parameter = signature.parameters.get(parameter_name)
            if parameter is None:
                return
            if (
                parameter_name in call_kwargs
                and call_kwargs[parameter_name] is not runtime_owned_value
            ):
                raise TypeError(
                    f"Callable {self.function_name!r} public kwargs cannot set "
                    f"runtime-owned parameter {parameter_name!r}."
                )
            if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
                raise TypeError(
                    f"Callable {self.function_name!r} runtime-owned parameter "
                    f"{parameter_name!r} cannot be positional-only."
                )
            call_kwargs[parameter_name] = runtime_owned_value

        overridable_parameters = self.overridable_runtime_parameter_names
        for parameter_name in (
            *(
                name
                for name in self.artifact_input_parameter_names
                if name not in call_kwargs or name in runtime_loaded_parameters
            ),
            self.runtime_context_parameter,
            self.runtime_adapter.require_parameter_name()
            if self.runtime_adapter is not None
            else None,
            *(
                parameter_type.require_parameter_name()
                for parameter_type in self.runtime_bound_parameter_types
                if parameter_type.require_parameter_name() not in overridable_parameters
            ),
            *self.config_bound_parameter_names,
        ):
            if parameter_name is not None:
                bind_runtime_owned(parameter_name)

        primary_input = self.primary_input_parameter_name
        call_args = () if primary_input is None else (runtime_owned_value,)
        try:
            signature.bind(*call_args, **call_kwargs)
        except TypeError as exc:
            raise TypeError(
                f"Callable {self.function_name!r} has invalid public kwargs for "
                f"canonical raw signature {signature}: {exc}"
            ) from exc
        resolved_annotations = self.canonical_parameter_annotations
        for parameter_name, value in kwargs.items():
            annotation = resolved_annotations.get(parameter_name)
            if declared_enum_type(annotation) is None:
                continue
            try:
                validate_annotation_value(
                    annotation,
                    value,
                    path=f"{self.function_name}.{parameter_name}",
                )
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    f"Callable {self.function_name!r} has invalid public value "
                    f"for {parameter_name!r}: {exc}"
                ) from exc
        return tuple(kwargs.items())

    def validate_artifact_input_parameter_bindings(self) -> None:
        """Validate exact artifact occurrences against the normalized callable ABI."""
        artifact_parameters = {}
        parameters = self.canonical_signature.parameters
        for parameter_name in self.artifact_input_parameter_names:
            parameter = parameters.get(parameter_name)
            if parameter is None:
                raise ValueError(
                    f"Callable {self.function_name!r} does not declare parameter "
                    f"{parameter_name!r}."
                )
            artifact_parameters[parameter_name] = parameter
        specs_by_parameter: dict[str, list[ArtifactSpec]] = {}
        for spec in self.artifact_inputs:
            parameter_name = spec.parameter_name
            if parameter_name is None:
                continue
            if parameter_name not in artifact_parameters:
                raise ValueError(
                    f"Callable {self.function_name!r} artifact input {spec.ref()!r} "
                    f"binds undeclared artifact-fed parameter {parameter_name!r}."
                )
            parameter = artifact_parameters[parameter_name]
            if not spec.artifact_type.accepts_declared_parameter_annotation(
                parameter.annotation
            ):
                raise TypeError(
                    f"Callable {self.function_name!r} parameter "
                    f"{parameter_name!r} does not accept "
                    f"{spec.artifact_type.value} artifact payloads."
                )
            specs_by_parameter.setdefault(parameter_name, []).append(spec)

        for parameter_name, parameter in artifact_parameters.items():
            bound_specs = tuple(specs_by_parameter.get(parameter_name, ()))
            if not bound_specs:
                if parameter.default is inspect.Parameter.empty:
                    raise ValueError(
                        f"Callable {self.function_name!r} artifact-fed parameter "
                        f"{parameter_name!r} has no exact artifact declaration "
                        "binding."
                    )
                continue
            if len(bound_specs) <= 1 or self._allows_multiple_artifact_bindings(
                parameter
            ):
                continue
            bound_refs = tuple(spec.ref() for spec in bound_specs)
            for spec in bound_specs:
                spec.artifact_type.validate_scalar_parameter_bindings(
                    self.function_name,
                    parameter_name,
                    bound_refs,
                )

    def _allows_multiple_artifact_bindings(
        self,
        parameter: inspect.Parameter,
    ) -> bool:
        """Return whether one artifact-fed parameter accepts multiple exact specs."""
        if (
            self.runtime_adapter is not None
            and self.runtime_adapter.manages_artifact_inputs
        ):
            return True
        return special_input_parameter_accepts_sequence(parameter)

    def validate_dataset_scoped_abi(
        self,
        step_name: str,
        batch_type: type,
    ) -> tuple[Callable[..., object], tuple[tuple[type, str], ...]]:
        """Require the exact generic ABI for a dataset-scoped callable.

        Dataset-scoped callables always declare ``batch_type``
        (``RuntimeArtifactBatch``) and may additionally declare any number of
        ``ExecutionScopedValue`` subclasses via ``runtime_bound_parameters`` to
        receive domain-attached runtimes from ``ExecutingContext``.
        """
        if any(
            value is not None
            for value in (
                self.input_memory_type,
                self.output_memory_type,
                self.execution_memory_type,
                self.processing_contract,
            )
        ):
            raise ValueError(
                f"Dataset-scoped callable {self.function_name!r} in step "
                f"{step_name!r} cannot declare axis-local memory or processing "
                "contracts."
            )
        if self.runtime_adapter is not None:
            raise ValueError(
                f"Dataset-scoped callable {self.function_name!r} in step "
                f"{step_name!r} cannot declare a runtime image adapter."
            )
        declared_runtime_types = self.runtime_bound_parameter_types
        if batch_type not in declared_runtime_types:
            raise ValueError(
                f"Dataset-scoped callable {self.function_name!r} in step "
                f"{step_name!r} must declare {batch_type.__name__} as a "
                "runtime-bound parameter."
            )
        unsupported_runtime_types = tuple(
            param_type
            for param_type in declared_runtime_types
            if param_type is not batch_type
            and not issubclass(param_type, ExecutionScopedValue)
        )
        if unsupported_runtime_types:
            names = ", ".join(t.__name__ for t in unsupported_runtime_types)
            raise TypeError(
                f"Dataset-scoped callable {self.function_name!r} in step "
                f"{step_name!r} may only bind {batch_type.__name__} and "
                f"ExecutionScopedValue subclasses, got: {names}."
            )
        if self.runtime_image_execution_mode is not None:
            raise ValueError(
                f"Dataset-scoped callable {self.function_name!r} in step "
                f"{step_name!r} cannot declare an image execution mode."
            )

        runtime_callable = self.resolve_runtime_callable()
        signature_parameters = inspect.signature(runtime_callable).parameters
        bindings: list[tuple[type, str]] = []
        for param_type in declared_runtime_types:
            parameter_name = param_type.require_parameter_name()
            parameter = signature_parameters.get(parameter_name)
            if parameter is None:
                raise ValueError(
                    f"Dataset-scoped callable {self.function_name!r} in step "
                    f"{step_name!r} must declare keyword-only parameter "
                    f"{parameter_name!r}."
                )
            if (
                parameter.kind is not inspect.Parameter.KEYWORD_ONLY
                or parameter.default is not inspect.Parameter.empty
            ):
                raise ValueError(
                    f"Dataset-scoped callable {self.function_name!r} in step "
                    f"{step_name!r} parameter {parameter_name!r} must be required "
                    "and keyword-only."
                )
            bindings.append((param_type, parameter_name))
        return runtime_callable, tuple(bindings)

    def for_contract_runtime_contract_summary(self) -> str | None:
        """Handle contract presence for _runtime_contract_summary."""
        return None if self.processing_contract is None else self.processing_contract.key
