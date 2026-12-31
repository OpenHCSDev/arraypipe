"""Standalone ArrayPipe kernel application declaration for wheel smoke and Sphinx docs."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import distribution
from typing import ClassVar

from zmqruntime.config import NonBlankString

from arraypipe.application import Application, InstalledDistribution
from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.model_training.run_directory import ModelTraining
from arraypipe.util.import_authority import RuntimeImportAuthority


class ArrayPipeSmokeImportAuthority(RuntimeImportAuthority):
    """Runtime import authority for standalone ArrayPipe kernel wheel smoke probes."""

    package_name: ClassVar[str] = "arraypipe"


@dataclass(frozen=True, slots=True)
class ArrayPipeSmokeZMQConfig(CheckoutZMQConfig):
    """Execution transport declaration for standalone ArrayPipe kernel smoke runs."""

    ipc_socket_prefix: NonBlankString = "arraypipe-smoke-zmq"
    app_name: NonBlankString = "arraypipe"
    socket_root_env: ClassVar[str] = "ARRAYPIPE_SMOKE_SOCKET_ROOT"
    socket_root_dir_name: ClassVar[str] = ".arraypipe_smoke"
    import_authority: ClassVar[type[RuntimeImportAuthority]] = ArrayPipeSmokeImportAuthority


class ArrayPipeKernelSmokeApp(Application):
    """Default kernel application activated when smoke-testing ArrayPipe standalone."""

    name = "arraypipe"
    display_name = "ArrayPipe"
    version = distribution("arraypipe").version
    distribution = InstalledDistribution("arraypipe")
    zmq_config = ArrayPipeSmokeZMQConfig()
    mcp_module_name = "arraypipe.mcp"
    function_library_package = "arraypipe.model_training"
    native_function_package = "arraypipe.model_training"
    execution_launcher_module = "arraypipe.mcp"


def activate_default_kernel_smoke() -> type[Application]:
    """Activate ArrayPipeKernelSmokeApp and ModelTraining for standalone kernel runs."""
    ArrayPipeKernelSmokeApp.activate()
    if not AxisFamily.active_or_none():
        ModelTraining.activate()
    return ArrayPipeKernelSmokeApp


activate_default_kernel_smoke()
