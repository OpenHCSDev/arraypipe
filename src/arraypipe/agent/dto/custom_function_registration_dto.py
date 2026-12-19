from __future__ import annotations

from arraypipe.agent.capability_transport import tool_name
from arraypipe.agent.dto.execution_connection import ExecutionConnectionSpec
from arraypipe.agent.dto.function_catalog_control_dto import FunctionCatalogControlResponseBase
from arraypipe.agent.dto.functions import (
    FunctionCatalogControlRequestABC,
    FunctionCatalogEntry,
    FunctionCatalogOperationHandle,
)

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Self

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.path_policy import AgentPathPolicy
from arraypipe.callable.custom_function_sources import CustomFunctionSource
from arraypipe.array_callable.custom_functions.manager import CustomFunctionManager
from arraypipe.array_callable.custom_function_runtime import CustomFunctionRuntimeRegistry
from zmqruntime.config import TransportMode
from zmqruntime.messages import ProcessIdentity

from formbridge.contracts import AgentError, AgentResultEnvelope


@dataclass(frozen=True, slots=True)
class CustomFunctionRegistrationHandle(FunctionCatalogOperationHandle):
    """Content/owner proof for observing publication, not replay permission."""

    content_sha256: str
    function_name: str | None
    persist: bool
    storage_dir: str | None

    @classmethod
    def from_request(cls, request: CustomFunctionPublicationRequest) -> Self:
        return cls(
            connection=request.connection, server_identity=request.require_selected_server_identity(),
            content_sha256=CustomFunctionSource.content_digest(request.source_code.encode("utf-8")),
            function_name=request.function_name, persist=request.persist,
            storage_dir=request.storage_dir,
        )

    def require_named_source(self) -> CustomFunctionSource:
        if self.function_name is None:
            raise ValueError("Persisted registration observation requires its admitted name.")
        return CustomFunctionSource(self.function_name, self.content_sha256)

    def require_storage_dir(self) -> Path:
        """Decode this handle's admitted source store once for native/path owners."""
        if self.storage_dir is None:
            raise ValueError("Persisted registration observation requires its admitted store.")
        return Path(self.storage_dir)


class CustomFunctionRegistrationObservationOutcome(str, Enum):
    """Current canonical proofs; absence never establishes a failed mutation."""

    NOT_OBSERVED = "not_observed"
    PUBLISHED = "published"
    PERSISTED_ONLY = "persisted_only"
    REGISTERED = "registered"

    @classmethod
    def from_proofs(cls, *, published: bool, persisted: bool, persist: bool) -> Self:
        if published:
            return cls.REGISTERED if persisted or not persist else cls.PUBLISHED
        return cls.PERSISTED_ONLY if persisted else cls.NOT_OBSERVED


@dataclass(frozen=True, kw_only=True)
class CustomFunctionRegistrationObservation(AgentResultEnvelope):
    handle: CustomFunctionRegistrationHandle
    published_sources: tuple[CustomFunctionSource, ...] = ()
    persisted_source: CustomFunctionSource | None = None
    outcome: CustomFunctionRegistrationObservationOutcome = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome", CustomFunctionRegistrationObservationOutcome.from_proofs(
            published=bool(self.published_sources), persisted=self.persisted_source is not None,
            persist=self.handle.persist,
        ))


@dataclass(frozen=True, kw_only=True)
class CustomFunctionRegistrationTargetFields:
    """Shared endpoint target and storage directory for custom-function registration."""

    connection: ExecutionConnectionSpec = field(default_factory=ExecutionConnectionSpec)
    storage_dir: str | None = None
    server_identity: ProcessIdentity | None = None


@dataclass(frozen=True, slots=True)
class CustomFunctionPublicationRequest(
    CustomFunctionRegistrationTargetFields,
    FunctionCatalogControlRequestABC,
):
    """Shared source, admission and owner proofs for publication operations."""

    source_code: str
    persist: bool = True
    compact_signature: bool = True
    function_name: str | None = None
    admission_policy: AgentPathPolicy | None = field(default=None, repr=False, compare=False)

    def require_persisted_source_path(self) -> Path:
        """Decode the required persistence destination at the request boundary."""
        if self.function_name is None or self.storage_dir is None:
            raise ValueError("Persisted registration requires function_name and the endpoint's storage_dir.")
        root = Path(self.storage_dir).expanduser()
        if not root.is_absolute():
            raise ValueError("Custom function storage_dir must be absolute.")
        return CustomFunctionManager.source_path_for_name(root, self.function_name)

    def admitted(self, policy: AgentPathPolicy) -> Self:
        """Admit the exact destination before endpoint dispatch or source evaluation."""
        self.connection.require_port("Custom function registration")
        if self.persist:
            source_path = self.require_persisted_source_path()
            policy.assert_writable(source_path.parent)
            policy.assert_writable(source_path)
        return replace(self, admission_policy=policy)

    @abstractmethod
    def publish(
        self, manager: CustomFunctionManager,
        write_admission: Callable[[Path], Path],
    ) -> tuple[Callable, ...]:
        """Publish through the manager after endpoint and path admission."""
        ...

    def require_selected_server_identity(self) -> ProcessIdentity:
        """Project the admitted endpoint owner without claiming local execution.

        Error recovery and observation handles are built in the caller too.
        Their native identity must survive an uncertain source-bearing exchange;
        projecting that identity is not admission to evaluate source here.
        """
        if self.server_identity is None:
            raise ValueError("Custom registration has no admitted server identity.")
        return self.server_identity

    def require_server_identity(self) -> ProcessIdentity:
        """Require the same native owner that supplied the admission destination."""
        actual = ProcessIdentity.current()
        if self.server_identity != actual:
            raise ValueError(
                f"Custom registration selected server {self.server_identity!r}, "
                f"but reached {actual!r}; no source was evaluated."
            )
        return actual


@dataclass(frozen=True, slots=True)
class CustomFunctionRegistrationRequest(CustomFunctionPublicationRequest):
    """Register custom function source through the public custom-function manager."""

    wire_type = "arraypipe_custom_function_register"

    @classmethod
    def from_fields(
        cls, *, source_code: str, persist: bool = True,
        compact_signature: bool = True, function_name: str | None = None,
        storage_dir: str | None = None, host: str = ExecutionConnectionSpec().host,
        port: int | None = None, transport_mode: TransportMode | None = None,
        persistent: bool = ExecutionConnectionSpec().persistent,
    ) -> Self:
        """Public boundary: callers cannot supply their own write authority."""
        return cls(
            source_code=source_code, persist=persist, compact_signature=compact_signature,
            function_name=function_name, storage_dir=storage_dir,
            connection=ExecutionConnectionSpec.for_endpoint(
                host=host, port=port, transport_mode=transport_mode, persistent=persistent,
            ),
        )

    def publish(
        self, manager: CustomFunctionManager,
        write_admission: Callable[[Path], Path],
    ) -> tuple[Callable, ...]:
        return tuple(manager.register_from_code(
            self.source_code, persist=self.persist,
            expected_function_name=self.function_name,
            write_admission=write_admission,
        ))


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomFunctionUpdateRequest(CustomFunctionPublicationRequest):
    """Replace one persisted source through the same admitted publication path."""

    old_name: str
    wire_type = "arraypipe_custom_function_update"

    @classmethod
    def from_fields(
        cls, *, old_name: str, source_code: str, function_name: str,
        storage_dir: str, compact_signature: bool = True,
        host: str = ExecutionConnectionSpec().host,
        port: int | None = None, transport_mode: TransportMode | None = None,
        persistent: bool = ExecutionConnectionSpec().persistent,
    ) -> Self:
        """Select both source names without accepting caller-supplied authority."""
        return cls(
            old_name=old_name, source_code=source_code, function_name=function_name,
            storage_dir=storage_dir, compact_signature=compact_signature,
            connection=ExecutionConnectionSpec.for_endpoint(
                host=host, port=port, transport_mode=transport_mode, persistent=persistent,
            ),
        )

    def admitted(self, policy: AgentPathPolicy) -> Self:
        if not self.persist:
            raise ValueError("Custom function updates require persisted source.")
        admitted = super(CustomFunctionUpdateRequest, self).admitted(policy)
        policy.assert_writable(CustomFunctionManager.source_path_for_name(
            admitted.require_persisted_source_path().parent, self.old_name,
        ))
        return admitted

    def publish(
        self, manager: CustomFunctionManager,
        write_admission: Callable[[Path], Path],
    ) -> tuple[Callable, ...]:
        new_name = manager.update_custom_function(
            self.old_name, self.source_code,
            expected_function_name=self.function_name,
            write_admission=write_admission,
        )
        source = CustomFunctionSource(
            new_name, CustomFunctionSource.content_digest(self.source_code.encode("utf-8")),
        )
        declaration = CustomFunctionRuntimeRegistry.declaration_for_source(source)
        if declaration is None:
            raise RuntimeError("Updated custom source changed before its receipt was read.")
        return (declaration.metadata.func,)


@dataclass(frozen=True, slots=True)
class CustomFunctionRegistrationDestinationRequest(FunctionCatalogControlRequestABC):
    """Read the persistence owner's exact path without evaluating source."""

    function_name: str | None = None
    wire_type = "arraypipe_custom_function_registration_destination"

    def for_request_custom_function_registration_destination(self, storage_dir, manager_type):
        """Handle request presence for FunctionCatalogService.custom_function_registration_destination."""
        return str(manager_type.source_path_for_name(storage_dir, self.function_name)) if self.function_name is not None else None


@dataclass(frozen=True, slots=True)
class CustomFunctionRegistrationObservationRequest(FunctionCatalogControlRequestABC):
    handle: CustomFunctionRegistrationHandle
    wire_type = "arraypipe_custom_function_registration_observe"


@dataclass(frozen=True, slots=True)
class CustomFunctionRegistrationDestination:
    storage_dir: str
    source_file_path: str | None
    server_identity: ProcessIdentity = field(default_factory=ProcessIdentity.current)

    def require_request(self, request: CustomFunctionPublicationRequest) -> None:
        """Reject a different native store before sending executable source."""
        if not request.persist:
            return

        expected_file = request.require_persisted_source_path()
        expected_root = expected_file.parent
        if (
            Path(self.storage_dir).resolve(strict=False) != expected_root.resolve(strict=False)
            or self.source_file_path is None
            or Path(self.source_file_path).resolve(strict=False) != expected_file.resolve(strict=False)
        ):
            raise ValueError(
                f"Selected endpoint owns custom storage {self.storage_dir}, "
                f"source {self.source_file_path}, not requested {expected_file}; "
                "no source was dispatched."
            )

    def require_result(
        self, request: CustomFunctionPublicationRequest,
        result: CustomFunctionRegistrationResult,
    ) -> None:
        """Require the returned mutation receipt to identify the admitted owner."""
        if result.server_identity != self.server_identity or result.connection != request.connection:
            raise ValueError("Registration returned a different execution owner.")
        if result.persisted != request.persist:
            raise ValueError("Registration returned a different persistence policy.")
        if request.persist and (
            result.storage_dir != self.storage_dir
            or result.source_file_paths != (self.source_file_path,)
        ):
            raise ValueError("Registration returned a different persistence destination.")


@dataclass(frozen=True, kw_only=True, slots=True)
class CustomFunctionRegistrationResult(
    CustomFunctionRegistrationTargetFields,
    AgentResultEnvelope,
):
    """Result of registering custom function source through the public manager."""

    registered_count: int = 0
    persisted: bool = True
    source_file_paths: tuple[str, ...] = ()
    functions: tuple[FunctionCatalogEntry, ...] = ()
    next_steps: tuple[str, ...] = ()
    observation_handle: CustomFunctionRegistrationHandle | None = None

    @classmethod
    def uncertain_from_agent_error(
        cls, request: CustomFunctionPublicationRequest, cause: AgentError,
    ) -> Self:
        """Preserve an already-projected agent error and recovery identity."""
        handle = CustomFunctionRegistrationHandle.from_request(request)
        return cls(
            schema_version=SCHEMA_VERSION, persisted=request.persist,
            storage_dir=request.storage_dir, connection=request.connection,
            server_identity=request.server_identity, observation_handle=handle,
            errors=(cause,),
            next_steps=(f"Observe this observation_handle with {tool_name('get_custom_function_registration_status')}; do not replay source.",),
        )

    @classmethod
    def uncertain(
        cls, request: CustomFunctionPublicationRequest, error: Exception,
    ) -> Self:
        """Preserve the actual cause and same-owner read-only recovery identity."""
        cause = AgentError.from_exception(
            "custom_function_registration_uncertain", error,
            hint="Preserve the original request. Observe this handle; do not replay registration. Absence is not proof of no mutation.",
        )
        return cls.uncertain_from_agent_error(request, cause)


class CustomFunctionRegistrationControlResponse(
    FunctionCatalogControlResponseBase[CustomFunctionRegistrationResult]
):
    """Typed response carrying endpoint-owned custom registration results."""

    value_type = CustomFunctionRegistrationResult


class CustomFunctionRegistrationDestinationControlResponse(
    FunctionCatalogControlResponseBase[CustomFunctionRegistrationDestination]
):
    value_type = CustomFunctionRegistrationDestination


class CustomFunctionRegistrationObservationControlResponse(
    FunctionCatalogControlResponseBase[CustomFunctionRegistrationObservation]
):
    value_type = CustomFunctionRegistrationObservation
