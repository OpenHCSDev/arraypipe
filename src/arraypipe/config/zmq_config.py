"""Execution transport configuration parameterized by checkout import authority."""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

import sys

_POSIX_IPC_PATH_MAX_LEN = 103 if sys.platform == "darwin" else 107
from python_introspect import project_dataclass
from zmqruntime.execution.config import ExecutionTransportConfig

from arraypipe.util.import_authority import RuntimeImportAuthority


@dataclass(frozen=True, slots=True)
class CheckoutZMQConfig(ExecutionTransportConfig):
    """Execution transport config deriving a checkout-scoped IPC socket root.

    Domain subclasses bind ``socket_root_env``, ``socket_root_dir_name``, and
    ``import_authority`` once so every server and viewer spawned by that domain
    shares one isolated IPC namespace per checkout or installation.
    """

    socket_root_env: ClassVar[str] = "ARRAYPIPE_ZMQ_SOCKET_ROOT"
    socket_root_dir_name: ClassVar[str] = ".arraypipe-zmq"
    import_authority: ClassVar[type[RuntimeImportAuthority]]

    @classmethod
    def checkout_socket_root(cls) -> Path:
        """Socket root of this checkout or installation."""
        import_root = cls.import_authority.current().import_root
        digest = hashlib.sha256(str(import_root).encode("utf-8")).hexdigest()[:8]
        return Path.home() / cls.socket_root_dir_name / digest

    @classmethod
    def use_private_socket_root(cls) -> Path:
        """Give this process and its children a socket root of their own."""
        parent = cls.checkout_socket_root()
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
        os.environ[cls.socket_root_env] = str(root)
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        return root

    @classmethod
    def require_bindable_address(cls, url: str) -> None:
        """Refuse an IPC address the operating system cannot bind."""
        scheme, _, path = url.partition("://")
        if scheme == "ipc" and len(os.fsencode(path)) > _POSIX_IPC_PATH_MAX_LEN:
            raise ValueError(
                f"Socket path {path} is {len(os.fsencode(path))} bytes; the limit "
                f"is {_POSIX_IPC_PATH_MAX_LEN}. Set {cls.socket_root_env} to a shorter "
                "directory (a private server takes its directory from TMPDIR)."
            )

    def resolved(self) -> CheckoutZMQConfig:
        """The config a connection uses; the active-application stand-in resolves to the application's."""
        return self

    def socket_root(self) -> Path:
        config = self.resolved()
        declared = os.environ.get(config.socket_root_env)
        return Path(declared) if declared else config.checkout_socket_root()

    def with_default_port(self, default_port: int) -> Self:
        """Project this checkout ZMQ config onto an isolated default port."""
        return project_dataclass(type(self), self, default_port=default_port)


@dataclass(frozen=True, slots=True, kw_only=True)
class RetainedSocketRootConfig(CheckoutZMQConfig):
    """Transport configuration retaining the namespace selected at launch."""

    namespace_root: Path

    @classmethod
    def capture(cls, config: CheckoutZMQConfig) -> Self:
        resolved = config.resolved()
        return project_dataclass(
            cls, resolved, namespace_root=resolved.socket_root().absolute()
        )

    def socket_root(self) -> Path:
        return self.namespace_root

    def require_launch_config(self, config: CheckoutZMQConfig) -> None:
        """Require the requested configuration to match the admitted launch."""
        if type(self).capture(config) != self:
            raise ValueError("Runtime configuration differs from its admitted launch plan")
