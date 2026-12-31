"""Default running-UI bridge application declaration derived from ``Application.active()``."""

from __future__ import annotations

from dataclasses import make_dataclass
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Annotated

from formbridge.bridge.application import UiBridgeApplication
from formbridge.bridge.dto import UiBridgeConnectionFields
from python_introspect import EnvironmentVariable
from zmqruntime.config import NonBlankString, PositiveInteger, SocketPort, TransportMode

from arraypipe.agent.path_policy import (
    agent_default_window_snapshot_dir,
    AgentPathPolicy,
)
from arraypipe.application import Application, FromActiveApplication
from arraypipe.runtime.log_files import get_current_log_file_path


@lru_cache(maxsize=None)
def _ui_bridge_connection_environment_type(
    application: type[Application],
) -> type[UiBridgeConnectionFields]:
    """Build the environment-bound connection fields class for one application."""
    return make_dataclass(
        f"{application.__name__}UiBridgeEnvironment",
        [
            (
                "host",
                Annotated[
                    NonBlankString | None,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_HOST")
                    ),
                ],
                None,
            ),
            (
                "port",
                Annotated[
                    SocketPort | None,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_PORT")
                    ),
                ],
                None,
            ),
            (
                "transport_mode",
                Annotated[
                    TransportMode | None,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_TRANSPORT_MODE")
                    ),
                ],
                None,
            ),
            (
                "timeout_ms",
                Annotated[
                    PositiveInteger | None,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_TIMEOUT_MS")
                    ),
                ],
                None,
            ),
            (
                "auth_token",
                Annotated[
                    NonBlankString | None,
                    EnvironmentVariable(
                        application.environment_variable("UI_BRIDGE_AUTH_TOKEN")
                    ),
                ],
                None,
            ),
        ],
        bases=(UiBridgeConnectionFields,),
        frozen=True,
        slots=True,
    )


class ApplicationUiBridgeApplication(UiBridgeApplication):
    """Abstract UI-bridge application base derived from the active ``Application``.

    Concrete subclasses declare ``protocol_version`` (the registry key) so
    exactly one ``UiBridgeApplication`` registers per process; all transport,
    descriptor, and environment bindings derive from ``Application.active()``.
    """

    protocol_version: ClassVar[str | None] = None
    endpoint_application = FromActiveApplication(
        lambda app: app.endpoint_application()
    )
    transport_config = FromActiveApplication(lambda app: app.zmq_config)
    runtime_name = FromActiveApplication(lambda app: app.display_name)
    descriptor_file_variable = FromActiveApplication(
        lambda app: app.ui_bridge_descriptor_file_variable()
    )
    descriptor_directory_variable = FromActiveApplication(
        lambda app: app.ui_bridge_descriptor_directory_variable()
    )
    server_name = FromActiveApplication(
        lambda app: f"{app.display_name}UiBridgeServer"
    )
    service_name = FromActiveApplication(lambda app: f"{app.name}.ui_bridge")

    @classmethod
    def connection_environment(cls) -> UiBridgeConnectionFields:
        return _ui_bridge_connection_environment_type(Application.active())()

    @classmethod
    def window_snapshot_dir(cls) -> Path:
        return agent_default_window_snapshot_dir()

    @classmethod
    def output_path_policy(cls) -> AgentPathPolicy:
        return AgentPathPolicy.from_environment()

    @classmethod
    def log_file_path(cls) -> str | None:
        return get_current_log_file_path()
