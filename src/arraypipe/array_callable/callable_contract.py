"""Typed callable contracts used by compiler phases.

This module centralizes metadata extraction from processing callables so the
compiler has one source of truth for memory and artifact declarations.
"""
from __future__ import annotations


import dataclasses
import inspect
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Any,
    Mapping,
    get_type_hints,
)

from arraypipe.artifacts.plans import ArtifactOutputPlan, ArtifactSpecRef
from arraypipe.artifacts.specs import ArtifactSpec, ArtifactSpecCollection
from arraypipe.array_artifacts.payload_kinds import (
    MeasurementsArtifactType,
    RelationshipsArtifactType,
)
from arraypipe.array_callable.callable_contract_runtime import (
    CallableContractRuntimeMixin,
    _callable_namespace,
    _resolve_declared_callable,
)
from arraypipe.array_callable.callable_declaration_values import (
    CallableDeclaration,
    CallableNamespace,
)
from arraypipe.callable.callable_declarations import (
    CallableImportIdentity,
    CallableReferenceBase,
)
from arraypipe.callable.callable_declared_fields import (
    DeclaredSignature,
    _is_function_reference,
)
from arraypipe.callable.function_contract_metadata import FunctionContractAttribute
from arraypipe.callable.runtime_batch_executors import RuntimeBatchCallableFamily
from arraypipe.payload.aligned_image_payload import pack_aligned_image_outputs
from arraypipe.payload.aligned_image_slice_context import AlignedImageSliceContext
from arraypipe.payload.aligned_image_stacks import AlignedImageStack
from arraypipe.payload.runtime_output_matching import (
    RuntimeMatchedOutput,
    split_runtime_output,
)
from arraypipe.payload.runtime_plane_projection import (
    RuntimePlaneAxisValueProjection,
    owned_runtime_value,
)
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection


@dataclass(frozen=True, kw_only=True)
class CallableContract(CallableContractRuntimeMixin):
    """A callable's declaration bound to the callable it was read from.

    The declaration fields are inherited; this class adds the callable
    identity and what invoking it needs: the runtime callable, the semantic
    signature, kwarg validation and the positional return ABI.
    """

    canonical_return_output_specs: ArtifactSpecCollection = dataclasses.field(
        init=False,
        repr=False,
        compare=False,
    )
    trailing_return_output_specs: ArtifactSpecCollection = dataclasses.field(
        init=False,
        repr=False,
        compare=False,
    )
    _return_specs_by_ref: Mapping[ArtifactSpecRef, ArtifactSpec] = dataclasses.field(
        init=False,
        repr=False,
        compare=False,
    )
    canonical_return_output_refs: tuple[ArtifactSpecRef, ...] = dataclasses.field(
        init=False,
        repr=False,
        compare=False,
    )
    _trailing_return_output_refs: tuple[ArtifactSpecRef, ...] = dataclasses.field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Capture the declared positional ABI once, before any returned values.

        A ref may fill a second return slot only when the declaration names
        that slot in ``repeated_return_slots``; any other repeat is rejected.
        """
        CallableDeclaration.__post_init__(self)
        outputs = self.artifact_outputs
        repeated_slots = frozenset(self.repeated_return_slots)
        by_ref: dict[ArtifactSpecRef, ArtifactSpec] = {}
        for position, spec in enumerate(outputs):
            ref = spec.ref()
            if position in repeated_slots:
                if by_ref.get(ref) != spec:
                    raise ValueError(
                        f"Callable return slot {position} is declared as a repeat, "
                        f"but no earlier slot declares {spec!r}."
                    )
                continue
            if ref in by_ref:
                raise ValueError(
                    f"Callable output ABI contains duplicate artifact ref {ref!r}."
                )
            by_ref[ref] = spec
        if any(position >= len(outputs) for position in repeated_slots):
            raise ValueError(
                f"Callable repeated return slots {self.repeated_return_slots!r} "
                f"exceed its {len(outputs)} declared output slot(s)."
            )
        canonical_count = self.execution_scope.canonical_return_count(outputs)
        refs = tuple(spec.ref() for spec in outputs)
        object.__setattr__(
            self,
            "canonical_return_output_specs",
            ArtifactSpecCollection(outputs[:canonical_count]),
        )
        object.__setattr__(
            self,
            "trailing_return_output_specs",
            ArtifactSpecCollection(outputs[canonical_count:]),
        )
        object.__setattr__(
            self,
            "_return_specs_by_ref",
            MappingProxyType(by_ref),
        )
        object.__setattr__(
            self,
            "canonical_return_output_refs",
            refs[:canonical_count],
        )
        object.__setattr__(
            self,
            "_trailing_return_output_refs",
            refs[canonical_count:],
        )

    def __reduce__(
        self,
    ) -> tuple[Callable[..., CallableContract], tuple[Any, ...]]:
        """Serialize immutable mapping-backed executors across worker queues."""
        if self.runtime_batch_executors is None:
            return (
                _rebuild_callable_contract,
                (
                    type(self),
                    self.field_values(),
                    self.func,
                    self.function_name,
                    self.module_name,
                ),
            )
        return (
            _rebuild_callable_contract_with_executors,
            (
                type(self),
                self.field_values(),
                self.func,
                self.function_name,
                self.module_name,
                dict(self.runtime_batch_executors),
            ),
        )

    @classmethod
    def from_callable(
        cls,
        func: Callable[..., object] | CallableReferenceBase,
    ) -> CallableContract:
        """Build a contract from callable attributes once at compiler boundary."""
        projection = CallableProjection.from_callable(func)
        declaration = CallableDeclaration.from_namespace(
            projection.namespace, projection.name,
        )
        if callable(projection.func):
            declaration = declaration.bound_to_callable(
                projection.func,
                context_declared=(
                    FunctionContractAttribute.runtime_context_parameter
                    in projection.namespace
                ),
            )
        return cls(
            **declaration.field_values(),
            func=func,
            function_name=projection.name,
            module_name=projection.module_name,
            runtime_batch_executors=RuntimeBatchCallableFamily(
                func=func,
                raw_processing_function=declaration.raw_processing_function,
            ).executors(),
        )

    @property
    def declaration(self) -> CallableDeclaration:
        """The declaration alone, without the callable it is bound to."""
        return CallableDeclaration(**self.field_values())

    @property
    def main_flow_outputs(self) -> ArtifactSpecCollection:
        """Return declared outputs eligible for the canonical image flow."""

        return ArtifactSpecCollection(
            spec for spec in self.artifact_outputs if spec.participates_in_main_flow
        )

    def contextualize_returned_canonical_output(
        self,
        returned_output: Any,
        *,
        plane_projection: RuntimePlaneAxisValueProjection | None = None,
    ) -> Any:
        """Attach the compiled canonical ABI to one exact returned image axis."""


        canonical_specs = self.canonical_return_output_specs.specs
        if len(canonical_specs) <= 1:
            return returned_output
        canonical_output, trailing_outputs = split_runtime_output(returned_output)
        canonical_output = owned_runtime_value(canonical_output)
        output_values = canonical_output.canonical_return_output_slices(
            canonical_specs=canonical_specs,
            function_name=self.function_name,
            plane_projection=plane_projection,
            slice_value_for_plane=RuntimeSliceProjection.value_for_slice,
        )
        if output_values is None:
            return returned_output
        if len(output_values) != len(canonical_specs):
            raise ValueError(
                f"{self.function_name} returned {len(output_values)} "
                "canonical output value(s) for "
                f"{len(canonical_specs)} compiled output spec(s)."
            )
        contextualized_output = pack_aligned_image_outputs(
            output_values,
            slice_contexts=AlignedImageSliceContext.main_flow_for_artifact_specs(
                canonical_specs
            ),
        )
        return (
            (contextualized_output, *trailing_outputs)
            if trailing_outputs
            else contextualized_output
        )

    def resolve_returned_output(
        self, returned_output: Any
    ) -> dict[ArtifactSpecRef, Any]:
        """Resolve every output in the callable ABI."""


        canonical_output, trailing_values = split_runtime_output(returned_output)
        trailing_specs = self.trailing_return_output_specs.specs
        if len(trailing_values) != len(trailing_specs):
            raise ValueError(
                "Runtime callable trailing return count does not match its "
                f"declared trailing output slots: {len(trailing_values)} != "
                f"{len(trailing_specs)}."
            )
        resolved: dict[ArtifactSpecRef, Any] = {}
        canonical_specs = self.canonical_return_output_specs.specs
        if len(canonical_specs) == 1:
            resolved[self.canonical_return_output_refs[0]] = canonical_output
        elif canonical_specs:
            if not isinstance(canonical_output, AlignedImageStack):
                raise TypeError(
                    "Multiple canonical output specs require an AlignedImageStack with "
                    "one exact named slice context per output."
                )
            resolved.update(
                canonical_output.output_values_for_artifact_specs(canonical_specs)
            )
        # A declared repeated slot refills its output; the first slot's value is kept.
        for ref, value in zip(
            self._trailing_return_output_refs, trailing_values, strict=True,
        ):
            resolved.setdefault(ref, value)
        return resolved

    def resolve_returned_plan_values(
        self,
        returned_output: Any,
        selected_output_plans: tuple[ArtifactOutputPlan, ...],
    ) -> tuple[
        dict[ArtifactSpecRef, Any],
        tuple[RuntimeMatchedOutput, ...],
    ]:
        """Resolve the complete ABI and bind exact selected runtime plans once."""

        returned_values = self.resolve_returned_output(returned_output)
        specs_by_ref = self._return_specs_by_ref
        selected_refs: set[ArtifactSpecRef] = set()
        matched_outputs: list[RuntimeMatchedOutput] = []
        for plan in selected_output_plans:
            if not isinstance(plan, ArtifactOutputPlan):
                raise TypeError(
                    "Selected runtime outputs must be ArtifactOutputPlan values, "
                    f"got {type(plan).__name__}."
                )
            ref = plan.ref()
            if ref in selected_refs:
                raise ValueError(
                    f"Selected runtime output plans contain duplicate ref {ref!r}."
                )
            selected_refs.add(ref)
            spec = specs_by_ref.get(ref)
            if spec is None:
                raise ValueError(
                    f"Selected output plan {ref!r} is not declared by the callable ABI."
                )
            matched_outputs.append((plan, spec, returned_values[ref]))
        return returned_values, tuple(matched_outputs)

    @property
    def main_flow_supplies_primary_image(self) -> bool:
        """Whether the runtime passes main-flow pixels as the primary argument.

        Such a callable runs once per main-flow cohort.
        """
        adapter = self.runtime_adapter
        return self.accepts_implicit_main_flow_input and not (
            adapter is not None and adapter.manages_artifact_inputs
        )

    @property
    def uses_measurement_artifacts(self) -> bool:
        """Whether any declared input or output artifact is a measurement or relationship table."""
        measurement_kinds = {MeasurementsArtifactType, RelationshipsArtifactType}
        return any(
            spec.artifact_type in measurement_kinds
            for spec in (*self.artifact_inputs, *self.artifact_outputs)
        )

    def resolve_canonical_raw_callable(self) -> Callable[..., object]:
        """Return the declaration-owned callable whose signature defines behavior."""
        declared = self.raw_processing_function
        return _resolve_declared_callable(self.func if declared is None else declared)

    def canonical_raw_import_identity(self) -> CallableImportIdentity:
        """Return the complete import identity of the canonical raw callable."""

        return CallableImportIdentity.from_callable(
            self.resolve_canonical_raw_callable()
        )

    def resolve_signature(self, raw_callable: Callable[..., object]) -> inspect.Signature:
        """Resolve the semantic ABI once after declaration preparation."""
        signature = inspect.signature(raw_callable)
        annotations = (
            self.request_binding.public_annotations_dict
            if self.request_binding is not None
            else get_type_hints(raw_callable, include_extras=True)
        )
        return signature.replace(
            parameters=tuple(
                parameter.replace(annotation=annotations.get(name, parameter.annotation))
                for name, parameter in signature.parameters.items()
            ),
            return_annotation=annotations.get("return", signature.return_annotation),
        )

    @property
    def canonical_parameter_annotations(self) -> Mapping[str, object]:
        """Derive annotations from the original semantic signature owner."""
        return {
            name: parameter.annotation
            for name, parameter in self.canonical_signature.parameters.items()
        }

    def with_prepared_signature(self) -> CallableContract:
        """Snapshot each actual target independently after declaration preparation."""
        canonical = self.resolve_canonical_raw_callable()
        runtime = self.resolve_raw_runtime_callable()
        return dataclasses.replace(
            self,
            prepared_canonical_signature=self.resolve_signature(canonical),
            prepared_runtime_signature=(
                None if runtime is canonical else self.resolve_signature(runtime)
            ),
        )

    def for_contract_contract_of(self):
        """Handle contract presence for CallableProjection.contract_of."""
        if self.prepared_canonical_signature is None:
            return self.with_prepared_signature()
        return self


def _rebuild_callable_contract(
    contract_type: type[CallableContract],
    declaration_values: dict[str, Any],
    func: Callable[..., object] | CallableReferenceBase,
    function_name: str,
    module_name: str | None,
) -> CallableContract:
    """Rebuild a CallableContract without runtime batch executors."""
    return contract_type(
        **declaration_values,
        func=func,
        function_name=function_name,
        module_name=module_name,
        runtime_batch_executors=None,
    )


def _rebuild_callable_contract_with_executors(
    contract_type: type[CallableContract],
    declaration_values: dict[str, Any],
    func: Callable[..., object] | CallableReferenceBase,
    function_name: str,
    module_name: str | None,
    executors: Mapping[Any, Callable[..., Any]],
) -> CallableContract:
    """Rebuild a CallableContract with immutable batch executors."""
    return contract_type(
        **declaration_values,
        func=func,
        function_name=function_name,
        module_name=module_name,
        runtime_batch_executors=MappingProxyType(executors),
    )


def _mutable_callable_namespace(func: Any) -> MutableMapping[str, Any]:
    """Return the writable metadata namespace for a Python callable."""
    namespace = vars(func)
    if not isinstance(namespace, MutableMapping):
        raise TypeError(f"{func!r} does not expose a mutable metadata namespace.")
    return namespace


@dataclass(frozen=True)
class CallableProjection:
    """Nominal view over callable metadata used at compiler/runtime boundaries."""

    func: Any
    name: str
    module_name: str | None
    namespace: CallableNamespace

    @classmethod
    def from_callable(cls, func: Any) -> CallableProjection:
        """Project a callable or compiler function reference into stable metadata."""
        if _is_function_reference(func):
            name = func.function_name
            module_name = func.original_module
        else:
            name = func.__name__
            module_name = func.__module__
        namespace = _callable_namespace(func)
        if not isinstance(name, str):
            raise TypeError(
                f"Callable name must be a string, got {type(name).__name__}."
            )
        if module_name is not None and not isinstance(module_name, str):
            raise TypeError(
                f"{name!r}.__module__ must be a string or None, "
                f"got {type(module_name).__name__}."
            )
        return cls(func=func, name=name, module_name=module_name, namespace=namespace)

    def has_published_signature(self) -> bool:
        """Whether catalog preparation already published this callable's signature."""
        return DeclaredSignature().read(
            self.namespace.get(FunctionContractAttribute.canonical_signature),
            owner=f"{self.name!r}.{FunctionContractAttribute.canonical_signature}",
        ) is not None

    def declared_callable(self) -> Any:
        """Keep ready library references or resolve live authored targets, preparing nothing."""
        if self.has_published_signature():
            return self.func
        return _resolve_declared_callable(self.func)

    def declared_contract(self) -> CallableContract:
        """The contract read from the declaration alone, preparing nothing.

        A signature is read from the callable's annotations and preparation never
        changes it. Authoring a pipeline (converting a ``.cppipe``, lowering a
        function pattern) runs no kernel, so it must neither compile nor load
        one: kernels belong to the catalog preparation of the process that executes.
        """
        return self.contract_of(self.declared_callable())

    def contract_of(self, resolved: Any) -> CallableContract:
        contract = CallableContract.from_callable(resolved)
        contract = contract.for_contract_contract_of()
        return dataclasses.replace(
            contract, func=self.func, function_name=self.name,
            module_name=self.module_name,
        )

    def warm_canonical_signature(self) -> None:
        """Publish prepared target signatures only after all library hooks finish."""
        contract = CallableContract.from_callable(self.func).with_prepared_signature()
        contract.publish_signatures(_mutable_callable_namespace(self.func))

    def prepare_targets(self) -> tuple[Any, ...]:
        """Return wrapper/raw callables that may carry preparation metadata."""
        targets: list[Any] = []
        seen: set[int] = set()
        pending = [self.func]
        while pending:
            target = pending.pop()
            target_id = id(target)
            if target_id in seen:
                continue
            seen.add(target_id)
            targets.append(target)
            namespace = _callable_namespace(target)
            raw = namespace.get(FunctionContractAttribute.raw_processing_function)
            if callable(raw):
                pending.append(raw)
            wrapped = namespace.get("__wrapped__")
            if callable(wrapped):
                pending.append(wrapped)
        return tuple(targets)
