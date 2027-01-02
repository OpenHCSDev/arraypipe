"""ZMQ execution server hosting the application's callable catalog and preparation."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Generic, TypeVar

from zmqruntime.startup import EndpointStartupStatusCallback

from arraypipe.agent.dto.custom_function_registration_dto import (
    CustomFunctionRegistrationControlResponse,
    CustomFunctionRegistrationDestinationControlResponse,
    CustomFunctionRegistrationDestinationRequest,
    CustomFunctionRegistrationObservationControlResponse,
    CustomFunctionRegistrationObservationRequest,
    CustomFunctionPublicationRequest,
    CustomFunctionRegistrationRequest,
    CustomFunctionRegistrationResult,
    CustomFunctionUpdateRequest,
)
from arraypipe.agent.dto.function_catalog_control_dto import (
    FunctionCatalogControlRequest,
    FunctionCatalogControlResponse,
    FunctionCatalogPreparationCancelRequest,
    FunctionCatalogPreparationControlResponse,
    FunctionCatalogPreparationStartRequest,
    FunctionCatalogPreparationStateControlResponse,
    FunctionCatalogPreparationStatusRequest,
    FunctionDetailControlRequest,
    FunctionDetailControlResponse,
    FunctionReferenceControlRequest,
    FunctionReferenceControlResponse,
)
from arraypipe.agent.dto.functions import (
    FunctionCatalogControlRequestABC,
    FunctionCatalogPreparationHandle,
    FunctionCatalogPreparationState,
    FunctionSearchRequest,
)
from arraypipe.agent.exceptions import AgentFacingErrorMixin
from arraypipe.agent.services.function_catalog_service_base import (
    FunctionCatalogServiceABC,
)
from arraypipe.agent.services.local_function_catalog_service import (
    LocalFunctionCatalogService,
)
from arraypipe.runtime.zmq.zmq_control import (
    _CONTROL_BOUNDARY_ERRORS,
    ZMQControlMessageStrategy,
    ZMQControlRequestContext,
)
from arraypipe.runtime.zmq.zmq_execution_server import ZMQExecutionServer
from arraypipe.runtime.zmq.zmq_execution_server_launcher import main as launch_execution_server
import signal
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import replace
from formbridge.contracts import AgentError
from threadpoolctl import threadpool_info
from zmqruntime import OperationCancellation
from zmqruntime.messages import ProcessIdentity
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.execution_connection import ExecutionConnectionSpec
from arraypipe.agent.dto.functions import (
    FunctionCatalogPreparationOutcome as Outcome,
)
from arraypipe.array_callable.registry_service import RegistryService
import ast
import logging
import sys
import types
from collections.abc import Iterator, Mapping
from importlib import import_module
from importlib.machinery import PathFinder
from arraypipe.application import Application
from arraypipe.array_callable.custom_functions.manager import CustomFunctionManager
from arraypipe.array_callable.unified_registry import FunctionMetadata



def import_modules(node: ast.ImportFrom) -> Iterator[str]:
    """The module name a `from ... import` spells: none for bare relative `from . import`."""

    match node:
        case ast.ImportFrom(module=str() as module):
            yield module

logger = logging.getLogger(__name__)

_registry_lock = threading.RLock()

_registry_initialized = False

_external_projection_exports: dict[str, set[str]] = {}

_external_projection_modules: set[str] = set()

_DYNAMIC_EXEC_CALLS = frozenset({"exec", "eval"})

class _ImportProjectionVisitor(ast.NodeVisitor):
    """Collect static module imports and flag dynamic exec/eval/import calls."""

    def __init__(self, app_name: str) -> None:
        self._app_name = app_name
        self.requested_modules: set[str] = set()
        self.requires_projection = False

    def visit_Import(self, node: ast.Import) -> None:
        self.requested_modules.update(alias.name for alias in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.requires_projection = True
            return
        if node.module == self._app_name:
            self.requested_modules.update(
                f"{self._app_name}.{alias.name}" for alias in node.names
            )
            return
        self.requested_modules.update(import_modules(node))

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in _DYNAMIC_EXEC_CALLS:
            self.requires_projection = True
            return
        is_dynamic_import = (
            isinstance(func, ast.Name) and func.id == "__import__"
        ) or (isinstance(func, ast.Attribute) and func.attr == "import_module")
        if is_dynamic_import:
            match node.args:
                case [ast.Constant(value=str(module_name)), *_]:
                    self.requested_modules.add(module_name)
                case _:
                    self.requires_projection = True
                    return
        self.generic_visit(node)


def pipeline_source_requires_import_projection(source: str) -> bool:
    """Admit direct imports without building the external virtual-module view.

    The registry owns virtual ``<app>.<library>`` modules, while real
    application package children are importable without registry initialization.
    Dynamic imports conservatively retain the full projection.
    """
    app_name = Application.active().name
    app_package = import_module(app_name)
    app_search_paths = getattr(app_package, "__path__", None)

    visitor = _ImportProjectionVisitor(app_name)
    visitor.visit(ast.parse(source))
    if visitor.requires_projection:
        return True

    for module_name in visitor.requested_modules:
        parts = module_name.split(".")
        if len(parts) < 2 or parts[0] != app_name:
            continue
        top_level_module = f"{app_name}.{parts[1]}"
        if PathFinder.find_spec(top_level_module, app_search_paths) is None:
            return True
    return False

def _create_external_virtual_modules(
    all_functions: Mapping[str, FunctionMetadata],
) -> None:
    """Reconcile the canonical external-callable import projection."""
    app = Application.active()
    app_prefix = f"{app.name}."

    external_functions_by_module: dict[str, dict[str, Callable]] = {}
    for metadata in all_functions.values():
        virtual_module = metadata.registry.public_projection_module(metadata)
        if virtual_module is None:
            continue
        external_functions_by_module.setdefault(virtual_module, {})[
            metadata.func.__name__
        ] = metadata.func

    all_virtual_modules = {
        ".".join(parts[:index])
        for virtual_module in external_functions_by_module
        for parts in (virtual_module.split("."),)
        for index in range(2, len(parts) + 1)
    }
    created_modules = []
    with _registry_lock:
        for virtual_module, previous_names in _external_projection_exports.items():
            module = sys.modules.get(virtual_module)
            if module is None:
                continue
            desired_names = external_functions_by_module.get(virtual_module, {})
            for function_name in previous_names - desired_names.keys():
                vars(module).pop(function_name, None)

        for virtual_module in sorted(all_virtual_modules):
            if virtual_module in sys.modules:
                continue
            module = types.ModuleType(virtual_module)
            module.__doc__ = (
                f"{app.display_name} decorated callable projection for "
                f"{virtual_module.removeprefix(app_prefix)}"
            )
            if any(
                candidate.startswith(f"{virtual_module}.")
                for candidate in all_virtual_modules
            ):
                module.__path__ = []
            sys.modules[virtual_module] = module
            parent_name, _, child_name = virtual_module.rpartition(".")
            created_parent: types.ModuleType | None = sys.modules.get(parent_name)
            if created_parent is not None and child_name not in vars(created_parent):
                setattr(created_parent, child_name, module)
            _external_projection_modules.add(virtual_module)
            created_modules.append(virtual_module)

        for virtual_module, functions in external_functions_by_module.items():
            module = sys.modules[virtual_module]
            for function_name, func in functions.items():
                setattr(module, function_name, func)

        stale_modules = _external_projection_modules - all_virtual_modules
        for virtual_module in sorted(stale_modules, reverse=True):
            module = sys.modules.pop(virtual_module, None)
            parent_name, _, child_name = virtual_module.rpartition(".")
            stale_parent: types.ModuleType | None = sys.modules.get(parent_name)
            if (
                stale_parent is not None
                and vars(stale_parent).get(child_name) is module
            ):
                vars(stale_parent).pop(child_name, None)
            _external_projection_modules.discard(virtual_module)

        _external_projection_exports.clear()
        _external_projection_exports.update(
            {
                module_name: set(functions)
                for module_name, functions in external_functions_by_module.items()
            }
        )

    if created_modules:
        logger.info(
            "Created %d external callable modules",
            len(created_modules),
        )

def initialize_registry() -> None:
    """Prepare canonical metadata, custom sources, and public import projections."""
    global _registry_initialized
    with _registry_lock:
        if _registry_initialized:
            return

    RegistryService.get_all_functions_with_metadata()
    CustomFunctionManager().load_all_custom_functions()
    metadata = RegistryService.get_all_functions_with_metadata()
    _create_external_virtual_modules(metadata)

    with _registry_lock:
        _registry_initialized = True
    logger.info(
        "Function catalog initialized with %d canonical entries",
        len(metadata),
    )

class FunctionCatalogPreparation:
    """Own one lazily started endpoint catalog preparation operation."""

    @staticmethod
    def prepare_persistent_catalog(
        *, status_callback: Callable[[str], None] | None = None
    ) -> None:
        """Prepare registered kernels and metadata under owned-process cancellation."""

        def cancel_preparation(_signal_number, _frame) -> None:
            raise CancelledError

        previous_handler = signal.signal(signal.SIGTERM, cancel_preparation)
        try:
            RegistryService.prepare_in_current_process(status_callback=status_callback)
        finally:
            signal.signal(signal.SIGTERM, previous_handler)

    def __init__(
        self,
        function_catalog: FunctionCatalogServiceABC,
    ) -> None:
        self._lock = threading.RLock()
        self._future: Future[None] | None = None
        self._thread: threading.Thread | None = None
        self._cancellation = OperationCancellation()
        self._function_catalog = function_catalog
        self._snapshot = EndpointStartupStatus(
            sequence=0,
            phase=EndpointStartupPhase.PREPARING_CAPABILITIES,
            message="Function catalog has not been requested",
            timestamp=0.0,
        )

    @staticmethod
    def _future_completed_successfully(future: Future[None]) -> bool:
        """Whether ``future`` finished without cancellation or an exception."""
        if not future.done() or future.cancelled():
            return False
        return future.exception() is None

    def ensure_started(self) -> Future[None]:
        """Coalesce preparation of the current projections, not historical READY."""

        with self._lock:
            prepare = self._function_catalog.prepare
            if self._future is not None:
                if not self._future_completed_successfully(self._future):
                    return self._future
                if self._function_catalog.projections_current():
                    return self._future
                prepare = self._function_catalog.prepare_projections
            future = self._new_preparation_future()
            if future.cancelled():
                return future
            thread = threading.Thread(
                target=self._prepare,
                args=(future, prepare),
                name="arraypipe-function-catalog-preparation",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return future

    def _new_preparation_future(self) -> Future[None]:
        """Create this owner's future while the caller holds its lifecycle lock."""
        future: Future[None] = Future()
        self._future = future
        if self._cancellation.requested():
            future.cancel()
        else:
            self._set_message("Starting function catalog preparation")
        return future

    def prepare_before_serving(
        self,
        status_callback: Callable[[EndpointStartupStatus], None] | None = None,
    ) -> None:
        """Warm in the server main thread before accepting endpoint requests."""
        with self._lock:
            future = self._new_preparation_future() if self._future is None else None
        if future is not None and not future.cancelled():
            if status_callback is not None:
                status_callback(self.snapshot())
            self._prepare(future, self._prepare_current_process, status_callback)
        self.wait_until_ready(status_callback)

    def _prepare_current_process(self, *, status_callback, cancellation) -> None:
        """Use the registry owner and project its already-prepared catalogue."""
        if cancellation.requested():
            raise CancelledError
        status_callback("Preparing registered callables in the execution server")
        self.prepare_persistent_catalog(status_callback=status_callback)
        if cancellation.requested():
            raise CancelledError
        self._function_catalog.prepare_projections(
            status_callback=status_callback,
            cancellation=cancellation,
        )
        if cancellation.requested():
            raise CancelledError

        RegistryService.freeze_prepared_catalog_once()

    def cancel_and_join(self) -> None:
        """Cancel and join the exact preparation operation owned here."""

        self._cancellation.cancel()
        with self._lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

        RegistryService.release_prepared_catalog()

    def wait_until_ready(
        self,
        status_callback: Callable[[EndpointStartupStatus], None] | None = None,
        *,
        observation_interval_seconds: float = 1.0,
    ) -> None:
        """Wait for the owned operation while projecting its latest status."""

        future = self.ensure_started()
        while not future.done():
            snapshot = self.snapshot()
            if status_callback is not None:
                status_callback(snapshot)
            try:
                future.result(timeout=observation_interval_seconds)
            except FutureTimeoutError:
                continue
        snapshot = self.snapshot()
        if status_callback is not None:
            status_callback(snapshot)
        future.result()

    def snapshot(self) -> EndpointStartupStatus:
        """Return the latest immutable preparation update."""

        with self._lock:
            return self._snapshot

    def start(
        self, connection: ExecutionConnectionSpec
    ) -> FunctionCatalogPreparationState:
        """Start/coalesce the existing future and return its responsive handle."""
        connection.require_port("Function catalog preparation")
        handle = FunctionCatalogPreparationHandle(connection, ProcessIdentity.current())
        self.ensure_started()
        return self.observe(handle)

    def observe(
        self, handle: FunctionCatalogPreparationHandle
    ) -> FunctionCatalogPreparationState:
        """Project this future, never wait, restart or build another job store."""
        handle.require_current_owner()
        errors = ()
        with self._lock:
            future, snapshot = self._future, self._snapshot
            if future is None:
                outcome = Outcome.NOT_STARTED
            elif future.cancelled():
                outcome = Outcome.CANCELLED
            elif not future.done():
                outcome = (
                    Outcome.CANCELLING
                    if self._cancellation.requested()
                    else Outcome.PENDING
                )
            elif (error := future.exception()) is not None:
                outcome = Outcome.FAILED
                errors = (
                    AgentError(
                        code="function_catalog_preparation_failed",
                        message=str(error),
                        exception_type=type(error).__name__,
                    ),
                )
            else:
                if self._function_catalog.projections_current():
                    outcome = Outcome.READY
                else:
                    outcome = Outcome.NOT_STARTED
                    snapshot = replace(
                        snapshot,
                        phase=EndpointStartupPhase.PREPARING_CAPABILITIES,
                        message="Current function catalog projections require preparation",
                    )
        return FunctionCatalogPreparationState(
            schema_version=SCHEMA_VERSION,
            handle=handle,
            outcome=outcome,
            progress=snapshot,
            errors=errors,
        )

    def cancel_preparation(
        self, handle: FunctionCatalogPreparationHandle
    ) -> FunctionCatalogPreparationState:
        """Signal the same owner promptly; its thread unwinds the supervised child."""
        handle.require_current_owner()
        self._cancellation.cancel()
        return self.observe(handle)

    def _set_message(
        self,
        message: str,
        *,
        phase: EndpointStartupPhase = EndpointStartupPhase.PREPARING_CAPABILITIES,
    ) -> None:
        with self._lock:
            self._snapshot = EndpointStartupStatus(
                sequence=self._snapshot.sequence + 1,
                phase=phase,
                message=message,
                timestamp=time.time(),
            )

    def _prepare(
        self,
        future: Future[None],
        prepare: Callable[..., None],
        observer: Callable[[EndpointStartupStatus], None] | None = None,
    ) -> None:
        """Complete this same future under either admitted preparation context."""

        def report(message: str) -> None:
            self._set_message(message)
            if observer is not None:
                observer(self.snapshot())

        try:
            prepare(
                status_callback=report,
                cancellation=self._cancellation,
            )
            if self._cancellation.requested():
                raise CancelledError
            threadpool_info()
            if self._cancellation.requested():
                raise CancelledError
        except CancelledError:
            self._set_message(
                "Function catalog preparation cancelled",
                phase=EndpointStartupPhase.FAILED,
            )
            future.cancel()
        except BaseException as error:
            self._set_message(str(error), phase=EndpointStartupPhase.FAILED)
            future.set_exception(error)
        else:
            self._set_message(
                "Function catalog ready", phase=EndpointStartupPhase.CONNECTED
            )
            future.set_result(None)



class FunctionCatalogContextMessageStrategy(ZMQControlMessageStrategy):
    """Control strategy bound to a catalog-hosting server context."""

    context: FunctionCatalogControlRequestContext


class FunctionCatalogMessageStrategy(FunctionCatalogContextMessageStrategy):
    """Template method for catalog requests gated by live preparation."""

    def _handle(self) -> dict:
        preparation = self.context.function_catalog_preparation
        future = preparation.ensure_started()
        if not future.done():
            snapshot = preparation.snapshot()
            return FunctionCatalogPreparationControlResponse(
                status=snapshot,
            ).to_control_response()
        future.result()
        return self.handle_ready()

    def handle_ready(self) -> dict:
        """Handle one request after the endpoint catalog is ready."""
        request = self.request_type.from_control_payload(self.message)
        return self.handle_ready_request(
            request,
            self.context.function_catalog,
        ).to_control_response()

    @abstractmethod
    def handle_ready_request(
        self,
        request: object,
        function_catalog: FunctionCatalogServiceABC,
    ) -> object:
        """Produce the typed control response for a decoded ready-catalog request."""


class FunctionCatalogReadMessageStrategy(FunctionCatalogMessageStrategy):
    """Project the execution endpoint's authoritative callable catalog."""

    request_type = FunctionCatalogControlRequest
    registry_key = request_type.wire_type

    def handle_ready_request(
        self,
        request: FunctionCatalogControlRequest,
        function_catalog: FunctionCatalogServiceABC,
    ) -> FunctionCatalogControlResponse:
        catalog = function_catalog.catalog(
            compact_signatures=request.compact_signatures,
        )
        return FunctionCatalogControlResponse(value=catalog)


class FunctionCatalogSearchMessageStrategy(FunctionCatalogMessageStrategy):
    """Run the catalog owner's search policy at the execution endpoint."""

    request_type = FunctionSearchRequest
    registry_key = request_type.wire_type

    def handle_ready_request(
        self,
        request: FunctionSearchRequest,
        function_catalog: FunctionCatalogServiceABC,
    ) -> FunctionCatalogControlResponse:
        catalog = function_catalog.search(
            query=request.query,
            library=request.library,
            limit=request.limit,
            compact_signatures=request.compact_signatures,
        )
        return FunctionCatalogControlResponse(value=catalog)


class FunctionDetailReadMessageStrategy(FunctionCatalogMessageStrategy):
    """Project one callable detail from an exact endpoint catalog revision."""

    request_type = FunctionDetailControlRequest
    registry_key = request_type.wire_type

    def handle_ready_request(
        self,
        request: FunctionDetailControlRequest,
        function_catalog: FunctionCatalogServiceABC,
    ) -> FunctionDetailControlResponse:
        function_catalog.require_revision(request.catalog_revision)
        detail = function_catalog.get(
            request.function_id,
            max_doc_chars=request.max_doc_chars,
            compact_signature=request.compact_signature,
        )
        return FunctionDetailControlResponse(value=detail)


class FunctionReferenceReadMessageStrategy(FunctionCatalogMessageStrategy):
    """Transport one exact compiler reference from the catalog owner."""

    request_type = FunctionReferenceControlRequest
    registry_key = request_type.wire_type

    def handle_ready_request(
        self,
        request: FunctionReferenceControlRequest,
        function_catalog: FunctionCatalogServiceABC,
    ) -> FunctionReferenceControlResponse:
        function_catalog.require_revision(request.catalog_revision)
        return FunctionReferenceControlResponse(
            value=function_catalog.reference(request.function_id),
        )


class CustomFunctionRegistrationDestinationMessageStrategy(
    FunctionCatalogContextMessageStrategy
):
    """Native store admission must not initialize/evaluate the function catalog."""

    request_type = CustomFunctionRegistrationDestinationRequest
    registry_key = request_type.wire_type

    def _handle(self) -> dict:
        request = self.request_type.from_control_payload(self.message)
        return CustomFunctionRegistrationDestinationControlResponse(
            value=self.context.function_catalog.custom_function_registration_destination(
                request
            ),
        ).to_control_response()


PreparationRequestT = TypeVar(
    "PreparationRequestT", bound=FunctionCatalogControlRequestABC
)


class FunctionCatalogPreparationMessageStrategy(
    FunctionCatalogContextMessageStrategy,
    Generic[PreparationRequestT],
):
    """Responsive projection of the existing native preparation owner."""

    request_type: ClassVar[type[FunctionCatalogControlRequestABC]]

    def _handle(self) -> dict:
        request = self.request_type.from_control_payload(self.message)
        return FunctionCatalogPreparationStateControlResponse(
            value=self.preparation_state(
                self.context.function_catalog_preparation, request
            ),
        ).to_control_response()

    @abstractmethod
    def preparation_state(
        self,
        preparation: FunctionCatalogPreparation,
        request: PreparationRequestT,
    ) -> FunctionCatalogPreparationState:
        """Each request owns its operation, not a string action bag."""


class StartFunctionCatalogPreparationStrategy(
    FunctionCatalogPreparationMessageStrategy[FunctionCatalogPreparationStartRequest],
):
    request_type = FunctionCatalogPreparationStartRequest
    registry_key = request_type.wire_type

    def preparation_state(
        self,
        preparation: FunctionCatalogPreparation,
        request: FunctionCatalogPreparationStartRequest,
    ) -> FunctionCatalogPreparationState:
        return preparation.start(request.connection)


class ReadFunctionCatalogPreparationStrategy(
    FunctionCatalogPreparationMessageStrategy[
        FunctionCatalogPreparationStatusRequest
    ],
):
    request_type = FunctionCatalogPreparationStatusRequest
    registry_key = request_type.wire_type

    def preparation_state(
        self,
        preparation: FunctionCatalogPreparation,
        request: FunctionCatalogPreparationStatusRequest,
    ) -> FunctionCatalogPreparationState:
        return preparation.observe(request.handle)


class CancelFunctionCatalogPreparationStrategy(
    FunctionCatalogPreparationMessageStrategy[
        FunctionCatalogPreparationCancelRequest
    ],
):
    request_type = FunctionCatalogPreparationCancelRequest
    registry_key = request_type.wire_type

    def preparation_state(
        self,
        preparation: FunctionCatalogPreparation,
        request: FunctionCatalogPreparationCancelRequest,
    ) -> FunctionCatalogPreparationState:
        return preparation.cancel_preparation(request.handle)


class CustomFunctionRegistrationMessageStrategy(
    FunctionCatalogContextMessageStrategy
):
    """Register custom source through the execution endpoint catalog owner."""

    request_type: type[CustomFunctionPublicationRequest] = CustomFunctionRegistrationRequest
    registry_key = request_type.wire_type

    def _handle(self) -> dict:
        request = self.request_type.from_control_payload(self.message)
        try:
            self.context.function_catalog_preparation.observe(
                FunctionCatalogPreparationHandle(
                    request.connection, request.require_server_identity()
                )
            ).require_ready()
            return CustomFunctionRegistrationControlResponse(
                value=self.context.function_catalog.register_custom_function(request),
            ).to_control_response()
        except AgentFacingErrorMixin as error:
            return CustomFunctionRegistrationControlResponse(
                value=CustomFunctionRegistrationResult.uncertain_from_agent_error(
                    request, error.to_agent_error()
                ),
            ).to_control_response()
        except _CONTROL_BOUNDARY_ERRORS as error:
            return CustomFunctionRegistrationControlResponse(
                value=CustomFunctionRegistrationResult.uncertain(request, error),
            ).to_control_response()


class CustomFunctionUpdateMessageStrategy(CustomFunctionRegistrationMessageStrategy):
    """Replace source with the shared readiness, admission and recovery protocol."""

    request_type = CustomFunctionUpdateRequest
    registry_key = request_type.wire_type


class CustomFunctionRegistrationObservationMessageStrategy(
    FunctionCatalogContextMessageStrategy
):
    """Read source proofs without catalog preparation or evaluation."""

    request_type = CustomFunctionRegistrationObservationRequest
    registry_key = request_type.wire_type

    def _handle(self) -> dict:
        request = self.request_type.from_control_payload(self.message)
        return CustomFunctionRegistrationObservationControlResponse(
            value=self.context.function_catalog.observe_custom_function_registration(
                request.handle
            ),
        ).to_control_response()


@dataclass(frozen=True, slots=True)
class FunctionCatalogControlRequestContext(ZMQControlRequestContext):
    """The control context of a catalog-hosting server."""

    function_catalog: FunctionCatalogServiceABC
    function_catalog_preparation: FunctionCatalogPreparation


class FunctionCatalogExecutionServer(ZMQExecutionServer):
    """Execution server owning a callable catalog and its async preparation."""

    function_catalog_type: ClassVar[type[FunctionCatalogServiceABC]] = (
        LocalFunctionCatalogService
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._function_catalog = self.function_catalog_type()
        self._function_catalog_preparation = FunctionCatalogPreparation(
            self._function_catalog
        )

    def prepare_runtime_capabilities(
        self,
        status_callback: EndpointStartupStatusCallback | None = None,
    ) -> None:
        self._function_catalog_preparation.prepare_before_serving(status_callback)
        super().prepare_runtime_capabilities(status_callback)

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            self._function_catalog_preparation.cancel_and_join()

    def prepare_pipeline_source(self, pipeline_code: str) -> None:
        """Load the application's callable import projection when the source imports from it."""
        if pipeline_source_requires_import_projection(pipeline_code):
            initialize_registry()

    def control_request_context(self) -> FunctionCatalogControlRequestContext:
        return FunctionCatalogControlRequestContext(
            compiled_artifacts=self._compiled_artifacts,
            function_catalog=self._function_catalog,
            function_catalog_preparation=self._function_catalog_preparation,
        )


def main() -> None:
    """Run ``FunctionCatalogExecutionServer`` as the default application worker."""
    launch_execution_server(execution_server_type=FunctionCatalogExecutionServer)


if __name__ == "__main__":
    main()
