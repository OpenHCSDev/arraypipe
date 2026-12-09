"""A non-image application on the arraypipe kernel: its dataset is a run directory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from arraypipe.application import Application, SourceCheckout
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.util.import_authority import RuntimeImportAuthority
from zmqruntime.config import NonBlankString


class TrainImportAuthority(RuntimeImportAuthority):
    package_name: ClassVar[str] = "trainapp"


@dataclass(frozen=True, slots=True)
class TrainZMQConfig(CheckoutZMQConfig):
    ipc_socket_prefix: NonBlankString = "trainapp-zmq"
    app_name: NonBlankString = "trainapp"
    socket_root_env: ClassVar[str] = "TRAINAPP_SOCKET_ROOT"
    socket_root_dir_name: ClassVar[str] = ".trainapp"
    import_authority: ClassVar[type[RuntimeImportAuthority]] = TrainImportAuthority


class TrainApp(Application):
    name = "trainapp"
    display_name = "trainapp"
    version = "0.0.1"
    distribution = SourceCheckout()
    zmq_config = TrainZMQConfig()
    function_library_package = "trainapp.libraries"
    native_function_package = "trainapp.stages"
    function_registry_module = "trainapp.libraries"
    execution_launcher_module = "trainapp.launcher"


TrainApp.activate()

from arraypipe.model_training.run_directory import ModelTraining  # noqa: E402

ModelTraining.activate()
