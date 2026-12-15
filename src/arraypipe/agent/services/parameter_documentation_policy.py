from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import ClassVar

from formbridge.services.help_document import HelpDocument
from formbridge.services.parameter_help_service import (
    dataclass_type_from_annotation,
    docstring_info_for_target,
)
from python_introspect import (
    UnifiedParameterAnalyzer,
    enum_import_path,
    enum_input_values,
    enum_member_names,
    parameter_exclusions,
)

from arraypipe.agent.dto.function_parameter_dto import (
    FunctionParameterSource,
    FunctionParameterSpec,
    SuppliedAsRuntimeAdapter,
    SuppliedByAgent,
    SuppliedByRuntime,
    SuppliedFromArtifactInput,
    SuppliedFromPrimaryInput,
)
from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.invocation_contract_providers import (
    PipelineInvocationContractProviderAuthority,
)


class SummaryView(ABC):
    """How much of a callable summary a catalog entry shows."""

    @classmethod
    @abstractmethod
    def bounded(cls, text: str) -> str:
        """Return ``text`` as this view shows it."""


@dataclass(frozen=True, slots=True)
class CallableParameterDocumentation:
    """Bound parameter and documentation projection for one callable."""

    variadic_kinds: ClassVar[frozenset[inspect._ParameterKind]] = frozenset(
        {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
    )

    func: Callable
    contract: CallableContract
    signature: inspect.Signature
    hidden_names: frozenset[str]
    supplied_by: Mapping[str, type[FunctionParameterSource]]

    @classmethod
    def for_callable(
        cls,
        func: Callable,
        contract: CallableContract | None = None,
    ) -> CallableParameterDocumentation:
        """Bind signature, exclusions, contract, and parameter suppliers once."""
        callable_contract = contract or CallableContract.from_callable(func)
        signature = inspect.signature(func)
        hidden_names = parameter_exclusions(func)
        supplied_by: dict[str, type[FunctionParameterSource]] = {
            name: SuppliedByAgent
            for name, parameter in signature.parameters.items()
            if cls._should_document(name, parameter)
        }
        for name in hidden_names:
            if name in supplied_by:
                supplied_by[name] = SuppliedByRuntime
        primary_input_name = callable_contract.primary_input_parameter_name
        if primary_input_name in supplied_by:
            supplied_by[primary_input_name] = SuppliedFromPrimaryInput
        for name in callable_contract.artifact_input_parameter_names:
            if name in supplied_by:
                supplied_by[name] = SuppliedFromArtifactInput
        for name in callable_contract.runtime_bound_parameter_names:
            if name in supplied_by:
                supplied_by[name] = SuppliedByRuntime
        runtime_context_parameter = callable_contract.runtime_context_parameter
        if runtime_context_parameter in supplied_by:
            supplied_by[runtime_context_parameter] = SuppliedByRuntime
        runtime_adapter = callable_contract.runtime_adapter
        if (
            runtime_adapter is not None
            and runtime_adapter.parameter_name in supplied_by
        ):
            supplied_by[runtime_adapter.parameter_name] = SuppliedAsRuntimeAdapter
        return cls(
            func=func,
            contract=callable_contract,
            signature=signature,
            hidden_names=hidden_names,
            supplied_by=MappingProxyType(supplied_by),
        )

    def detail_doc(self, metadata_doc: str = "") -> str | None:
        """Project authored prose from the original semantic callable owner.

        Runtime decorators can document controls that a host declaration removes.
        Their copied prose is not the public contract. Added parameter help stays
        on the final signature's typed parameter projection; request bindings
        remain semantic boundaries rather than being unwrapped to implementations.
        """
        doc = inspect.getdoc(self.contract.resolve_raw_runtime_callable())
        if doc is not None:
            return doc
        if metadata_doc.strip():
            return metadata_doc
        return None

    def summary(
        self,
        metadata_doc: str,
        view: type[SummaryView],
    ) -> str | None:
        doc = self.detail_doc(metadata_doc)
        if doc is None:
            return None
        for line in doc.splitlines():
            stripped = line.strip()
            if stripped:
                return view.bounded(stripped)
        return None

    @classmethod
    def _should_document(
        cls,
        name: str,
        parameter: inspect.Parameter,
        *,
        skip_keyword_bag: bool = False,
        hidden_names: frozenset[str] = frozenset(),
    ) -> bool:
        if name in hidden_names:
            return False
        if skip_keyword_bag and name == "kwargs":
            return False
        return parameter.kind not in cls.variadic_kinds

    def _agent_parameters(
        self,
        *,
        skip_keyword_bag: bool = False,
    ) -> tuple[inspect.Parameter, ...]:
        return tuple(
            parameter
            for name, parameter in self.signature.parameters.items()
            if self._should_document(
                name,
                parameter,
                skip_keyword_bag=skip_keyword_bag,
                hidden_names=self.hidden_names,
            )
            and issubclass(self.supplied_by[name], SuppliedByAgent)
        )

    def visible_signature(self) -> inspect.Signature:
        parameters = self._agent_parameters(skip_keyword_bag=True)
        visible_parameters = tuple(
            parameter.replace(annotation=inspect.Parameter.empty)
            for parameter in parameters
        )
        return self.signature.replace(parameters=visible_parameters)

    def parameter_specs(self) -> tuple[FunctionParameterSpec, ...]:
        authored_descriptions = docstring_info_for_target(self.func).parameters or {}
        analyzed_parameters = UnifiedParameterAnalyzer.analyze(self.func)
        specs = []
        for name, parameter in self.signature.parameters.items():
            if not self._should_document(name, parameter):
                continue
            supplier = self.supplied_by[name]
            specs.append(
                FunctionParameterSpec(
                    name=name,
                    annotation=_format_annotation(parameter.annotation),
                    default_repr=_format_default(parameter.default),
                    required=supplier.is_required_parameter(
                        has_default=parameter.default is not inspect.Parameter.empty
                    ),
                    supplied_by=supplier,
                    description=self._parameter_description(
                        authored_descriptions.get(name),
                        supplier,
                        annotation=(
                            analyzed_parameters[name].param_type
                            if name in analyzed_parameters
                            else parameter.annotation
                        ),
                    ),
                    enum_import_path=enum_import_path(parameter.annotation),
                    enum_members=enum_member_names(parameter.annotation),
                    enum_values=enum_input_values(parameter.annotation),
                )
            )
        return tuple(specs)

    def agent_parameter_names(self) -> tuple[str, ...]:
        ordinary = tuple(parameter.name for parameter in self._agent_parameters())
        runtime_names = (
            self.contract.runtime_owned_parameter_names
            | self.hidden_names
            | {self.contract.primary_input_parameter_name}
        )
        compile_only = tuple(
            name
            for name in PipelineInvocationContractProviderAuthority.compile_time_parameter_names(
                self.contract
            )
            if name not in runtime_names
        )
        return tuple(dict.fromkeys((*ordinary, *compile_only)))

    @staticmethod
    def _parameter_description(
        authored_description: str | None,
        supplier: type[FunctionParameterSource],
        *,
        annotation: object = inspect.Parameter.empty,
    ) -> str | None:
        """Compose declaration-owned field help with callable/runtime prose."""
        declaration = dataclass_type_from_annotation(annotation)
        if declaration is not None:
            document = HelpDocument.from_docstring_info(
                docstring_info_for_target(declaration)
            ).bounded()
            authored_description = "\n\n".join(
                part for part in (authored_description, document.content) if part
            )
        runtime_description = supplier.runtime_description
        if authored_description and runtime_description:
            return f"{authored_description.rstrip()} {runtime_description}"
        return authored_description or runtime_description or None


def _format_annotation(annotation) -> str | None:
    if annotation is inspect.Parameter.empty:
        return None
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation)


def _format_default(default) -> str | None:
    if default is inspect.Parameter.empty:
        return None
    if isinstance(default, Enum):
        return f"{type(default).__name__}.{default.name}"
    return repr(default)
