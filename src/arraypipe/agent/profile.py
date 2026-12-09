"""How one application presents itself to agents."""

from __future__ import annotations

from importlib import import_module
from typing import ClassVar

from arraypipe.application import Application
from arraypipe.registry import KeyedAutoRegistry
from arraypipe.session.session import Session


class AgentProfile(KeyedAutoRegistry, registry_key="application"):
    """The application-specific facts an agent server states about its application.

    An application names the module declaring its profile in
    ``Application.agent_profile_module``; the profile registers under the
    application's name. An application that declares no module presents the
    kernel's own capabilities with this base profile.
    """

    workflow_subject: ClassVar[str] = "array-processing"
    """What the application's pipelines process, as in "<subject> workflows"."""

    local_domain_guidance: ClassVar[str] = ""
    """Domain operating guidance appended to the local server instructions."""

    session_type: ClassVar[type[Session]] = Session
    """The session class an agent server's session tools act on."""

    @classmethod
    def active(cls) -> type[AgentProfile]:
        """The profile of the active application."""

        application = Application.active()
        if application.agent_profile_module is None:
            return AgentProfile
        import_module(application.agent_profile_module)
        return AgentProfile.__registry__[application.name]
