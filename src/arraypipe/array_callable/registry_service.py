"""
Registry Service - Clean function discovery and metadata access.

Provides unified access to all registry implementations with automatic discovery.
Follows OpenHCS generic solution principle - automatically adapts to new registries.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass
from typing import Optional, cast

from arraybridge.libraries import ArrayLibrary
from arraypipe.array_callable.callable_contract import CallableProjection
from arraypipe.callable.callable_declarations import (
    CallableImportIdentity,
    RegistryFunctionReferenceContract,
    importable_function,
)
from arraypipe.array_callable.callable_preparation import CallablePreparation
from arraypipe.callable.catalog_declarations import module_matches_catalog_declaration
from arraypipe.array_callable.custom_function_runtime import CustomFunctionRuntimeRegistry
from arraypipe.array_callable.unified_registry import (
    LIBRARY_REGISTRIES,
    FunctionMetadata,
    LibraryRegistryBase,
)
from arraypipe.util.process_environment import ProcessEnvironment
from objectstate import LazyDataclassFactory
from python_introspect import SignatureAnalyzer
from zmqruntime.process_launch import BackgroundProcessLaunchPolicy
from zmqruntime import OperationCancellation
from zmqruntime.client import endpoint_process

from arraypipe.application import Application
import multiprocessing
import signal
import traceback
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import field
from itertools import chain, islice
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from arraypipe.callable.processing_preparation import PreparationOperation


def _execute_cache_preparation(
    operations: tuple[PreparationOperation, ...], result_connection: Connection
) -> None:
    """Report completion while allowing the parent to terminate its exact worker."""

    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        for operation in operations:
            operation.execute()
    except BaseException:
        result_connection.send(traceback.format_exc()[-4000:])
        raise
    else:
        result_connection.send(None)
    finally:
        result_connection.close()


@dataclass(slots=True)
class PreparationCacheWorker:
    """Own one cache process and its completion channel through cancellation."""

    process: BaseProcess
    result_connection: Connection
    closed: bool = field(default=False, init=False)

    @classmethod
    def start(
        cls, context, operations: tuple[PreparationOperation, ...]
    ) -> PreparationCacheWorker:
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=_execute_cache_preparation, args=(operations, sender)
        )
        try:
            process.start()
        except BaseException:
            receiver.close()
            process.close()
            raise
        finally:
            sender.close()
        return cls(process, receiver)

    def wait(self) -> None:
        try:
            error = self.result_connection.recv()
        except EOFError as error:
            self.process.join()
            raise RuntimeError(
                f"Cache preparation worker exited without a result (exit code {self.process.exitcode})"
            ) from error
        self.process.join()
        if error is not None:
            raise RuntimeError(error)
        if self.process.exitcode != 0:
            raise RuntimeError(
                f"Cache preparation worker failed (exit code {self.process.exitcode})"
            )

    def close(self) -> None:
        """Release this owned worker once, including after early slot retirement."""

        if self.closed:
            return
        try:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=0.25)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1.0)
            if self.process.is_alive():
                raise TimeoutError("Cache preparation worker did not terminate")
            self.process.join()
            self.process.close()
            self.closed = True
        finally:
            self.result_connection.close()


def _schedulable_cpu_count() -> int:
    """CPUs this process may run on.

    Linux exposes the scheduler's affinity set. macOS has no affinity API:
    every online CPU is schedulable there.
    """
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


@dataclass(frozen=True, slots=True)
class PreparationCacheBatch:
    """Schedule derived cache operations without interpreting backend families.

    Stages run in order and each finishes before the next starts, so a later
    stage loads from the persistent cache what an earlier one compiled.
    """

    preparations: tuple[PreparationOperation, ...]
    hooks: tuple[PreparationOperation, ...] = ()

    @classmethod
    def from_callables(
        cls, callables: Iterable[Callable[..., object]]
    ) -> PreparationCacheBatch:
        """Registry kernels first, then the hooks that call them."""
        preparations = tuple(
            CallablePreparation.from_callable(func) for func in callables
        )
        sources = {
            operation.identity: operation
            for preparation in preparations
            for operation in preparation.cache_sources()
        }
        hooks = {
            operation.hook: operation
            for preparation in preparations
            for operation in preparation.hooks()
        }
        return cls(tuple(sources.values()), tuple(hooks.values()))

    def populate_child_caches(
        self,
        *,
        max_workers: int = 1,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        """Isolate declared cache work, never parent process-local readiness."""
        if max_workers < 1:
            raise ValueError("Preparation worker budget must be positive.")
        if "fork" not in multiprocessing.get_all_start_methods():
            return
        worker_capacity = min(max_workers, _schedulable_cpu_count())
        context = multiprocessing.get_context("fork")
        registry_operations = {
            operation.identity: operation
            for preparation in self.preparations
            for operation in preparation.cache_operations()
        }
        hook_operations = dict.fromkeys(
            operation
            for hook in self.hooks
            for operation in hook.cache_operations()
            if operation.identity not in registry_operations
        )
        registries, hooks = (
            tuple(
                operation
                for operation in operations
                if operation.can_prepare_in_child()
            )
            for operations in (registry_operations.values(), hook_operations)
        )
        # A registry operation compiles for seconds, so each gets a child. A
        # hook mostly loads what the registries cached, and a child costs about
        # a second before it does anything: hooks share one child per CPU.
        report_status = (
            (lambda _message: None) if status_callback is None else status_callback
        )
        for tasks in (
            tuple((operation,) for operation in registries),
            tuple(hooks[index::worker_capacity] for index in range(worker_capacity)),
        ):
            self._run_children(
                context, tuple(filter(None, tasks)), worker_capacity, report_status
            )

    @staticmethod
    def _run_children(
        context,
        tasks: tuple[tuple[PreparationOperation, ...], ...],
        worker_capacity: int,
        status_callback: Callable[[str], None],
    ) -> None:
        """Run each task in its own child, or all in one child on a single CPU."""
        pending = (
            iter(filter(None, (tuple(chain.from_iterable(tasks)),)))
            if worker_capacity == 1
            else iter(tasks)
        )
        with ExitStack() as resources:
            workers: list[PreparationCacheWorker] = []
            while True:
                for operations in islice(pending, worker_capacity - len(workers)):
                    worker = PreparationCacheWorker.start(context, operations)
                    resources.callback(worker.close)
                    workers.append(worker)
                if not workers:
                    break
                ready = wait(tuple(worker.result_connection for worker in workers))
                for worker in tuple(workers):
                    if worker.result_connection in ready:
                        worker.wait()
                        status_callback(
                            f"Prepared kernel cache worker {worker.process.pid}"
                        )
                        worker.close()
                        workers.remove(worker)



logger = logging.getLogger(__name__)


RegistryPreparationCallback = Callable[[str], None]


@dataclass(frozen=True)
class ResolvedRegistryFunction:
    """One local runtime projection paired with the reference that owns it."""

    reference: RegistryFunctionReferenceContract
    func: Callable


@dataclass(frozen=True, slots=True)
class RegisteredCallableLookup:
    """Registry identity and metadata lookup bound to one callable."""

    func: Callable

    def resolved_reference(self) -> RegistryFunctionReferenceContract | None:
        """Recover the exact owner of a locally reconstructed registry wrapper."""
        with RegistryService._registry_inventory_lock:
            return next(
                (
                    projection.reference
                    for projection in RegistryService._resolved_reference_callables.values()
                    if projection.func is self.func
                ),
                None,
            )

    def _matches_declared(self, metadata: FunctionMetadata, declared: Callable) -> bool:
        return inspect.unwrap(metadata.func) is declared

    def _metadata_from_declared_owner(self) -> FunctionMetadata | None:
        """Project one callable from a registry's declaration-local authority."""
        declared = inspect.unwrap(self.func)
        for registry_type in LibraryRegistryBase.declared_registry_types():
            metadata = registry_type.metadata_for_declared_callable(self.func)
            if metadata is not None and self._matches_declared(metadata, declared):
                return metadata
        return None

    def declared_metadata(self) -> tuple[str, FunctionMetadata] | None:
        """Return cached or declaration-local metadata without catalog preparation.

        Registry wrappers preserve their declaration through ``__wrapped__``.
        Comparing that nominal callable identity keeps transport code blind to
        library names, generated registry keys, and module naming conventions.
        """
        declared = inspect.unwrap(self.func)
        cached_metadata = RegistryService._metadata_cache
        if cached_metadata is not None:
            for composite_key, metadata in cached_metadata.items():
                if self._matches_declared(metadata, declared):
                    return composite_key, metadata

        local_metadata = self._metadata_from_declared_owner()
        if local_metadata is None:
            return None
        return local_metadata.composite_key, local_metadata

    def metadata(self) -> tuple[str, FunctionMetadata] | None:
        """Return a registry projection, preparing the catalog only as fallback."""
        local = self.declared_metadata()
        if local is not None:
            return local
        declared = inspect.unwrap(self.func)
        for composite_key, metadata in RegistryService.get_all_functions_with_metadata().items():
            if self._matches_declared(metadata, declared):
                return composite_key, metadata
        return None

    def registered_callable(self) -> Callable:
        """Project a declaration onto its registered runtime owner when present."""
        if self.resolved_reference() is not None:
            return self.func
        declared = inspect.unwrap(self.func)
        cached_metadata = RegistryService._metadata_cache
        if cached_metadata is not None:
            for metadata in cached_metadata.values():
                if self._matches_declared(metadata, declared):
                    return metadata.func

        local_metadata = self._metadata_from_declared_owner()
        return self.func if local_metadata is None else local_metadata.func


class RegistryService:
    """
    Clean service for registry discovery and function metadata access.

    Automatically discovers all registry implementations and provides
    unified access to their functions with caching.
    """

    _metadata_cache: Optional[dict[str, FunctionMetadata]] = None
    _registry_instances: tuple[LibraryRegistryBase, ...] | None = None
    _resolved_reference_callables: dict[
        tuple[str, CallableImportIdentity, str | None], ResolvedRegistryFunction
    ] = {}
    _registry_inventory_lock = threading.RLock()

    @classmethod
    def freeze_prepared_catalog_once(cls) -> None:
        """Exclude the prepared startup graph from later cyclic collections.

        Only endpoint startup calls this boundary. After declaration retirement
        or shutdown releases the graph, it must never capture subsequent jobs.
        Catalog and custom-source locks follow the existing inventory-first
        order; retirement needs only the source lifecycle lock.
        """
        CustomFunctionRuntimeRegistry.freeze_prepared_catalog_once(
            cls._registry_inventory_lock
        )

    @classmethod
    def release_prepared_catalog(cls) -> None:
        """Thaw before a captured source graph or endpoint is retired.

        Custom declaration mutations already hold this reentrant lifecycle
        lock. Do not acquire the inventory lock here and reverse its order.
        Ordinary GC remains enabled throughout both lifecycle operations.
        """
        CustomFunctionRuntimeRegistry.release_prepared_catalog()

    @classmethod
    def _registry_type_for_name(cls, registry_name: str):
        """Resolve one library registry without importing unrelated backend registries."""

        registry_type = dict.get(LIBRARY_REGISTRIES, registry_name)
        if registry_type is not None:
            return registry_type


        def eligible(module_name: str) -> bool:
            return module_matches_catalog_declaration(
                module_name,
                frozenset((registry_name,)),
                ("_registry_name",),
                str,
            )

        LIBRARY_REGISTRIES.discover_matching(eligible)
        registry_type = dict.get(LIBRARY_REGISTRIES, registry_name)
        return LIBRARY_REGISTRIES.get(registry_name) if registry_type is None else registry_type

    @classmethod
    def _canonical_lookup_catalog(
        cls, prepare_catalog: bool,
    ) -> Mapping[str, FunctionMetadata]:
        return (
            cls.get_all_functions_with_metadata()
            if prepare_catalog
            else cls.cached_metadata_snapshot()
        )

    @classmethod
    def metadata_for_canonical_key(cls, function_id: str) -> FunctionMetadata:
        """Ask the original registry declaration to resolve one public identity."""

        registry_name, separator, name = function_id.partition(":")
        registry_type = (
            cls._registry_type_for_name(registry_name)
            if separator and name
            else None
        )
        claims = () if registry_type is None else tuple(
            registry_type._canonical_metadata_claims(
                function_id,
                catalog_provider=cls._canonical_lookup_catalog,
            )
        )
        for metadata in claims:
            if metadata.composite_key != function_id:
                raise ValueError(
                    f"Canonical function {function_id!r} contradicts declaration "
                    f"{metadata.composite_key!r}."
                )
            metadata.require_current_declaration()
        if not claims:
            raise KeyError(f"Unknown canonical function ID {function_id!r}.")
        first = claims[0]
        if any(
            metadata.import_identity != first.import_identity
            or inspect.unwrap(metadata.func) is not inspect.unwrap(first.func)
            for metadata in claims[1:]
        ):
            raise ValueError(f"Canonical function {function_id!r} has ambiguous owners.")
        return first

    @classmethod
    def get_all_functions_with_metadata(
        cls,
        *,
        status_callback: RegistryPreparationCallback | None = None,
        cancellation: OperationCancellation | None = None,
    ) -> dict[str, FunctionMetadata]:
        """Get unified metadata for all functions from all registries."""
        with cls._registry_inventory_lock:
            if cls._metadata_cache is not None:
                logger.debug(
                    f"🎯 REGISTRY SERVICE: Using cached metadata ({len(cls._metadata_cache)} functions)"
                )
                return cls._metadata_cache

            emit_status = status_callback or logger.debug
            emit_status("Loading cached function catalog")
            registry_instances = cls._available_registry_instances()
            cached_functions = cls._load_valid_persistent_catalog(registry_instances)
            if cached_functions is None:
                cls.prepare_persistent_catalog(
                    status_callback=emit_status,
                    cancellation=cancellation,
                )
                emit_status("Loading the prepared function catalog")
                cached_functions = cls._load_valid_persistent_catalog(
                    registry_instances
                )
            if cached_functions is None:
                raise RuntimeError(
                    "Function registry preparation completed without producing a valid "
                    "persistent catalog."
                )
            cls._metadata_cache = cached_functions
            emit_status(f"Function catalog ready ({len(cached_functions)} functions)")
            return cached_functions

    @classmethod
    def cached_metadata_snapshot(cls) -> dict[str, FunctionMetadata]:
        """Return already-projected metadata without initiating preparation."""

        with cls._registry_inventory_lock:
            return {} if cls._metadata_cache is None else dict(cls._metadata_cache)

    @classmethod
    def prepare_in_current_process(
        cls, *, status_callback: RegistryPreparationCallback | None = None
    ) -> dict[str, FunctionMetadata]:
        """Prepare registered declarations before publishing execution readiness."""

        emit_status = status_callback or logger.debug
        emit_status("Discovering registered callables")
        if cls._metadata_cache is None:
            cls._metadata_cache = cls._metadata_from_instances(
                cls._available_registry_instances()
            )
        callables = tuple(dict.fromkeys(
            target
            for metadata in cls._metadata_cache.values()
            for target in CallableProjection.from_callable(metadata.func).prepare_targets()
        ))
        emit_status("Preparing registered kernel caches")
        PreparationCacheBatch.from_callables(callables).populate_child_caches(
            max_workers=os.cpu_count() or 1,
            status_callback=emit_status,
        )
        CallablePreparation.prepare_for_serving(callables, emit_status)
        emit_status("Resolving prepared callable signatures")
        for func in callables:
            CallableProjection.from_callable(func).warm_canonical_signature()
        emit_status("Preparing registered configuration source declarations")
        SignatureAnalyzer.prepare_dataclass_declarations(
            declaration
            for pair in LazyDataclassFactory.registered_type_pairs()
            for declaration in pair
        )
        emit_status(f"Registered kernels ready ({len(callables)} callables)")
        emit_status(f"Function catalog ready ({len(cls._metadata_cache)} callables)")
        return cls._metadata_cache

    @classmethod
    def _load_valid_persistent_catalog(
        cls,
        registry_instances: list[LibraryRegistryBase] | None = None,
    ) -> Optional[dict[str, FunctionMetadata]]:
        """Load every available registry only when all persistent caches are valid."""

        if registry_instances is None:
            registry_instances = cls._available_registry_instances()
        for registry_instance in registry_instances:
            if registry_instance.load_cached_functions() is None:
                return None
        return cls._metadata_from_instances(registry_instances)

    @classmethod
    def _available_registry_instances(cls) -> list[LibraryRegistryBase]:
        """Return the stable nominal registry inventory for this process."""

        with cls._registry_inventory_lock:
            if cls._registry_instances is not None:
                return list(cls._registry_instances)

            registry_instances = cls._discover_available_registry_instances()
            cls._registry_instances = tuple(registry_instances)
            return list(cls._registry_instances)

    @classmethod
    def _discover_available_registry_instances(cls) -> list[LibraryRegistryBase]:
        """Prove each registry once before admitting it to the catalog."""

        application = cast(type[Application], Application.active())
        importlib.import_module(application.function_registry_module)
        registry_instances: list[LibraryRegistryBase] = []
        registry_classes = list(LIBRARY_REGISTRIES.values())
        logger.debug(
            f"🎯 REGISTRY SERVICE: Found {len(registry_classes)} registered library registries"
        )

        for registry_class in registry_classes:
            if _cpu_only_mode_enabled() and not registry_class.supports_cpu_only():
                logger.info(
                    "CPU-only registry discovery skipping %s",
                    registry_class.__name__,
                )
                continue
            try:
                registry_instance = registry_class()
                if not registry_instance.is_available_for_catalog():
                    logger.warning(
                        "Library %s not available, skipping",
                        registry_instance.library_name,
                    )
                    continue
                registry_instances.append(registry_instance)
            except Exception as exc:
                logger.warning(
                    "Failed to load registry %s: %s",
                    registry_class.__name__,
                    exc,
                )
        return registry_instances

    @classmethod
    def _metadata_from_instances(
        cls,
        registry_instances: list[LibraryRegistryBase],
    ) -> dict[str, FunctionMetadata]:
        """Project registry-owned declarations into the unified lookup."""

        all_functions = {}
        for registry_instance in registry_instances:
            logger.debug(
                "🎯 REGISTRY SERVICE: Calling load_or_discover_functions for %s",
                registry_instance.library_name,
            )
            functions = registry_instance.load_or_discover_functions()
            logger.debug(
                "🎯 REGISTRY SERVICE: Retrieved %d %s functions",
                len(functions),
                registry_instance.library_name,
            )

            # Use composite keys to prevent function name collisions between backends
            # Format: "backend:function_name" (e.g., "torch:stack_percentile_normalize")
            for metadata in functions.values():
                all_functions[metadata.composite_key] = metadata

        logger.info(f"Total functions discovered: {len(all_functions)}")
        return all_functions

    @classmethod
    def prepare_persistent_catalog(
        cls,
        *,
        status_callback: RegistryPreparationCallback | None = None,
        cancellation: OperationCancellation | None = None,
    ) -> None:
        """Prepare registered declarations in a dedicated interpreter main thread."""

        if cancellation is not None and cancellation.requested():
            raise CancelledError
        status_callback = status_callback or logger.debug
        status_callback("Preparing function catalog and declared kernels")

        policy = BackgroundProcessLaunchPolicy.current(detached=False)
        command = (
            policy.python_executable(sys.executable),
            *Application.active().import_authority().current().module_process_arguments(
                Application.active().execution_launcher_module
            ),
            "--prepare-capabilities",
            "--log-level",
            "WARNING",
        )
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as output:
            process = subprocess.Popen(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                text=True,
                env=ArrayLibrary.child_environment(),
                **policy.popen_arguments(),
            )
            owned_process = endpoint_process(process)
            try:
                process_exit = owned_process.wait_for_exit(0.1)
                while process_exit is None:
                    if cancellation is not None and cancellation.requested():
                        raise CancelledError
                    process_exit = owned_process.wait_for_exit(0.1)
            except BaseException:
                if owned_process.is_alive():
                    owned_process.stop()
                raise
            output.seek(0)
            detail = output.read().strip()
        if process_exit.returncode != 0:
            raise RuntimeError(
                "Function registry preparation process failed"
                + (f": {detail[-4000:]}" if detail else ".")
            )

    @classmethod
    def for_callable(cls, func: Callable) -> RegisteredCallableLookup:
        """Bind callable identity lookup operations to one function."""
        return RegisteredCallableLookup(func)

    @classmethod
    def resolve_function_reference(
        cls,
        reference: RegistryFunctionReferenceContract,
    ) -> Callable:
        """Resolve one transported callable without preparing the global catalogue."""

        cache_key = (
            reference.composite_key,
            reference.import_identity,
            reference.declaration_revision,
        )
        with cls._registry_inventory_lock:
            cached = cls._resolved_reference_callables.get(cache_key)
            if cached is not None:
                return reference.require_current_declaration(cached.func)
            catalog_metadata = (
                None
                if cls._metadata_cache is None
                else cls._metadata_cache.get(reference.composite_key)
            )
            if catalog_metadata is not None:
                cls._validate_reference_metadata(reference, catalog_metadata)
                resolved = reference.require_current_declaration(catalog_metadata.func)
                cls._resolved_reference_callables[cache_key] = ResolvedRegistryFunction(
                    reference, resolved
                )
                return resolved

        try:
            registry_type = LIBRARY_REGISTRIES[reference.registry_name]
        except KeyError as exc:
            raise RuntimeError(
                f"Function registry {reference.registry_name!r} is unavailable."
            ) from exc


        declared = importable_function(
            reference.original_module,
            reference.function_name,
        )
        if not callable(declared):
            raise RuntimeError(
                f"Function {reference.original_module}.{reference.function_name} "
                "is not importable in this process."
            )
        declared = reference.require_current_declaration(declared)

        registry = registry_type()
        cls._require_declared_callable_composite_key(
            registry,
            declared,
            reference.composite_key,
        )
        contract = reference.declaration.processing_contract
        if contract is None:
            metadata = registry.metadata_for_declared_callable(declared)
            if metadata is None:
                raise RuntimeError(
                    f"Function {reference.composite_key!r} has no transported "
                    "processing contract."
                )
            resolved = metadata.func
        else:
            resolved = registry.reconstruct_cached_callable(declared, contract)

        with cls._registry_inventory_lock:
            resolved = reference.require_current_declaration(resolved)
            cls._resolved_reference_callables[cache_key] = ResolvedRegistryFunction(
                reference, resolved
            )
        return resolved

    @staticmethod
    def _require_declared_callable_composite_key(
        registry: LibraryRegistryBase,
        func: Callable,
        composite_key: str,
    ) -> None:
        """Validate a transported key against its original declaration inventory."""

        declared_keys = registry.composite_keys_for_declared_callable(func)
        if composite_key not in declared_keys:
            raise RuntimeError(
                f"Function reference {composite_key!r} contradicts "
                f"declaration-owned identity candidates {declared_keys!r}."
            )

    @staticmethod
    def _validate_reference_metadata(
        reference: RegistryFunctionReferenceContract,
        metadata: FunctionMetadata,
    ) -> None:
        """Reject transported identity fields that contradict catalog authority."""

        if metadata.composite_key != reference.composite_key:
            raise RuntimeError(
                f"Catalog metadata {metadata.composite_key!r} does not match "
                f"reference {reference.composite_key!r}."
            )
        if metadata.import_identity != reference.import_identity:
            raise RuntimeError(
                f"Function reference import identity "
                f"{reference.import_identity.import_path!r} contradicts canonical "
                f"identity {metadata.import_identity.import_path!r}."
            )

    @classmethod
    def clear_metadata_cache(cls) -> None:
        """Clear cached metadata to force re-discovery."""
        with cls._registry_inventory_lock:
            cls.release_prepared_catalog()
            cls._metadata_cache = None
            cls._registry_instances = None
            cls._resolved_reference_callables.clear()
        logger.info("Registry metadata cache cleared")


def _cpu_only_mode_enabled() -> bool:
    return ProcessEnvironment.cpu_only_mode()


def get_function(function_id: str) -> Callable:
    """Return the callable owned by one exact canonical function ID."""
    return RegistryService.metadata_for_canonical_key(function_id).func
