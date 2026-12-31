"""Native library thread-pool configuration for ArrayPipe execution processes."""

from __future__ import annotations

import os
from abc import abstractmethod
from typing import ClassVar

from arraypipe.registry import KeyedAutoRegistry

_NATIVE_THREAD_COUNT_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "OPENCV_FOR_THREADS_NUM",
    "NUMBA_NUM_THREADS",
)


class NativeThreadConfigurer(KeyedAutoRegistry, registry_key="name"):
    """Domain or backend hook invoked when configuring process native thread limits."""

    __registry__: ClassVar[dict[str, type[NativeThreadConfigurer]]] = {}
    name: ClassVar[str | None]

    @classmethod
    @abstractmethod
    def apply_thread_count(cls, thread_count: int) -> None:
        """Apply ``thread_count`` to the backend runtime owned by this configurer."""


def native_thread_count_environment_keys() -> tuple[str, ...]:
    """Return the variables owned by native-library thread configuration."""

    return _NATIVE_THREAD_COUNT_ENVIRONMENT_VARIABLES


def configure_native_thread_environment(thread_count: int) -> None:
    """Configure native runtimes imported later in this process or its children."""

    if thread_count < 1:
        raise ValueError("Native thread count must be positive.")

    value = str(thread_count)
    for variable in native_thread_count_environment_keys():
        os.environ.setdefault(variable, value)


def configure_native_thread_count(thread_count: int) -> None:
    """Configure future and already-loaded native runtimes for one process."""

    from threadpoolctl import threadpool_limits

    configure_native_thread_environment(thread_count)
    threadpool_limits(limits=thread_count)
    for configurer in NativeThreadConfigurer.__registry__.values():
        configurer.apply_thread_count(thread_count)
