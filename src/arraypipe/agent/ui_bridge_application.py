"""Default running-UI bridge application declaration derived from ``Application.active()``."""

from __future__ import annotations

from pathlib import Path

from formbridge.bridge.application import UiBridgeApplication

from arraypipe.agent.path_policy import (
    AgentPathLocationAuthority,
    AgentPathPolicy,
)
from arraypipe.application import FromActiveApplication
from arraypipe.runtime.log_files import get_current_log_file_path


class ApplicationUiBridgeApplication(UiBridgeApplication):
    """Abstract UI-bridge application base derived from the active ``Application``.

    Concrete subclasses declare ``protocol_version`` (the registry key) and
    ``connection_environment()`` so exactly one ``UiBridgeApplication`` registers
    per process.
    """

    protocol_version = None
    endpoint_application = FromActiveApplication(
        lambda app: app.endpoint_application()
    )
    transport_config = FromActiveApplication(lambda app: app.zmq_config)
    runtime_name = FromActiveApplication(lambda app: app.display_name)
    descriptor_file_variable = FromActiveApplication(
        lambda app: app.ui_bridge_descriptor_file_variable
    )
    descriptor_directory_variable = FromActiveApplication(
        lambda app: app.ui_bridge_descriptor_directory_variable
    )
    server_name = FromActiveApplication(
        lambda app: f"{app.display_name}UiBridgeServer"
    )
    service_name = FromActiveApplication(lambda app: f"{app.name}.ui_bridge")

    @classmethod
    def window_snapshot_dir(cls) -> Path:
        return AgentPathLocationAuthority.default_window_snapshot_dir()

    @classmethod
    def output_path_policy(cls) -> AgentPathPolicy:
        return AgentPathPolicy.from_environment()

    @classmethod
    def log_file_path(cls) -> str | None:
        return get_current_log_file_path()
