"""The application's presentation to agents: workflows and domain operating guidance."""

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
    source_package_names: ClassVar[tuple[str, ...]] = ("arraypipe",)
    mcp_server_profile_module: ClassVar[str | None] = None
    authoring_context_modules: ClassVar[tuple[str, ...]] = (
        "arraypipe.agent.authoring_contexts",
        "arraypipe.agent.services.default_authoring_sections",
    )
    """Modules declaring authoring contexts and sections loaded in order."""

    @classmethod
    def local_onboarding_guidance(cls) -> str:
        """Onboarding instructions inserted after the health_check prompt."""
        application = Application.active()
        return (
            f"If {application.display_name} is unfamiliar, call "
            f"{application.qualified_name('get_authoring_context')} with "
            "kind='first_use' before choosing tools. That context is a compact orientation and "
            "intent router: follow it with the one task-specific context relevant to the request "
            "instead of loading every guide. "
            "Return to these operating guides after a handoff or when the task changes; "
            "they are useful beyond first use. "
        )

    @classmethod
    def load_authoring_contexts(cls) -> None:
        """Import the declared authoring context and section modules for this profile."""
        for module_name in cls.authoring_context_modules:
            import_module(module_name)

    @classmethod
    def load_mcp_server_profile(cls) -> None:
        """Import the module declaring this application's McpServerProfile, if any."""
        if cls.mcp_server_profile_module is not None:
            import_module(cls.mcp_server_profile_module)

    @classmethod
    def active(cls) -> type[AgentProfile]:
        """The profile of the active application."""

        application = Application.active()
        if application.agent_profile_module is None:
            return AgentProfile
        import_module(application.agent_profile_module)
        return AgentProfile.__registry__[application.name]
