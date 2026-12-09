"""The services an application's agent capabilities run against."""

from __future__ import annotations

from functools import cached_property

from arraypipe.agent.path_policy import AgentPathPolicy
from arraypipe.agent.profile import AgentProfile
from arraypipe.agent.session_access import AgentPathDatasetAccess
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.session.session import Session
from arraypipe.session.session_policies import CallerThread, MainThread


class AgentContext:
    """One agent server's services, each built on first use.

    A capability names the service it calls; an application's context
    subclass declares the services its own capabilities need as further
    cached properties. A test or embedding replaces a service by assigning it
    before first use.
    """

    def __init__(
        self,
        *,
        path_policy: AgentPathPolicy,
        session_transport_config: CheckoutZMQConfig,
    ) -> None:
        self.path_policy = path_policy
        self.session_transport_config = session_transport_config
        self.main_thread: MainThread = CallerThread()

    def bind_main_thread(self, main_thread: MainThread) -> None:
        """Where the session runs work that touches ObjectState (the MCP main thread)."""

        self.main_thread = main_thread

    @cached_property
    def session(self) -> Session:
        """The headless session every session tool acts on."""

        return AgentProfile.active().session_type(
            transport_config=self.session_transport_config,
            global_config=GlobalPipelineConfig(),
            main_thread=self.main_thread,
            dataset_access=AgentPathDatasetAccess(self.path_policy),
        )
