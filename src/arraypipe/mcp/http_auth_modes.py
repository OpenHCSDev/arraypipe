"""HTTP MCP authentication mode policies and token introspection payloads."""

from __future__ import annotations

import hmac
import time
from abc import abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from arraypipe.application import Application
from arraypipe.registry import KeyedAutoRegistry


class McpHttpAuthenticationMode(KeyedAutoRegistry, registry_key="name"):
    """Authentication contract for one hosted MCP deployment.

    Each mode is a subclass; ``name`` is its spelling in the application's
    ``<APP>_MCP_HTTP_AUTH_MODE`` and in the hosted plugin packet.
    """

    name: ClassVar[str | None]
    requires_oauth: ClassVar[bool]
    """This mode requires the nested OAuth policy."""
    access_qualifier: ClassVar[str]
    """Auth-specific copy without restating capability access."""

    @classmethod
    @abstractmethod
    def tool_security_schemes(
        cls,
        required_scopes: tuple[str, ...],
    ) -> tuple[dict[str, object], ...]:
        """Project this mode into MCP tool security-scheme metadata."""

    @staticmethod
    def named(name: str) -> type[McpHttpAuthenticationMode]:
        """Return the mode spelled ``name``."""
        mode = McpHttpAuthenticationMode.__registry__.get(name)
        if mode is None:
            raise ValueError(
                "Hosted MCP authentication mode must be one of: "
                + ", ".join(McpHttpAuthenticationMode.__registry__)
            )
        return mode

    @staticmethod
    def from_oauth_policy(
        oauth: McpHttpOAuthSettings | None,
    ) -> type[McpHttpAuthenticationMode]:
        """Derive the mode from the materialized variant policy."""
        if oauth is None:
            return PublicReadOnlyAccess
        return OAuthIntrospectionAccess

    @classmethod
    def oauth_settings_from_environment(cls) -> McpHttpOAuthSettings | None:
        """The OAuth introspection policy this mode reads from the application's environment."""
        application = Application.active()
        return McpHttpOAuthSettings(
            issuer_url=application.required_environment_value("MCP_HTTP_ISSUER_URL"),
            introspection_url=application.required_environment_value("MCP_HTTP_INTROSPECTION_URL"),
            introspection_client_id=application.required_environment_value(
                "MCP_HTTP_INTROSPECTION_CLIENT_ID"
            ),
            introspection_client_secret=application.required_environment_value(
                "MCP_HTTP_INTROSPECTION_CLIENT_SECRET"
            ),
            tenant_subject=application.required_environment_value("MCP_HTTP_TENANT_SUBJECT"),
            required_scopes=tuple(
                application.required_environment_value("MCP_HTTP_REQUIRED_SCOPES").split()
            ),
        )


class PublicReadOnlyAccess(McpHttpAuthenticationMode):
    """Anyone may call the read-only tools."""

    name = "public_read_only"
    requires_oauth = False
    access_qualifier = "public"

    @classmethod
    def tool_security_schemes(
        cls,
        required_scopes: tuple[str, ...],
    ) -> tuple[dict[str, object], ...]:
        return ({"type": "noauth"},)

    @classmethod
    def oauth_settings_from_environment(cls) -> None:
        return None


class OAuthIntrospectionAccess(McpHttpAuthenticationMode):
    """Callers present OAuth tokens checked by introspection."""

    name = "oauth_introspection"
    requires_oauth = True
    access_qualifier = "authenticated, subject-isolated"

    @classmethod
    def tool_security_schemes(
        cls,
        required_scopes: tuple[str, ...],
    ) -> tuple[dict[str, object], ...]:
        return (
            {
                "type": "oauth2",
                "scopes": list(required_scopes),
            },
        )


@dataclass(frozen=True, slots=True)
class McpHttpOAuthSettings:
    """OAuth introspection policy for one subject-isolated deployment."""

    issuer_url: str
    introspection_url: str
    introspection_client_id: str
    introspection_client_secret: str
    tenant_subject: str
    required_scopes: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not self.introspection_client_id.strip()
            or self.introspection_client_id != self.introspection_client_id.strip()
            or not self.introspection_client_secret
        ):
            raise ValueError(
                "OAuth introspection client credentials must be non-empty."
            )
        if not self.tenant_subject.strip() or self.tenant_subject != (
            self.tenant_subject.strip()
        ):
            raise ValueError(
                "A non-empty, trimmed tenant subject is required."
            )
        if not self.required_scopes or any(
            not scope or any(character.isspace() for character in scope)
            for scope in self.required_scopes
        ):
            raise ValueError("At least one OAuth scope is required.")


@dataclass(frozen=True, slots=True)
class _TokenIntrospectionPayload:
    """Typed RFC 7662 token introspection response fields."""

    active: object
    iss: str
    sub: str
    aud: object
    exp: object
    scope: str
    client_id: object

    def audiences(self) -> tuple[str, ...]:
        if isinstance(self.aud, str):
            return (self.aud,)
        if isinstance(self.aud, list) and all(
            isinstance(value, str) for value in self.aud
        ):
            return tuple(self.aud)
        return ()

    def to_access_token(
        self,
        *,
        token: str,
        oauth: McpHttpOAuthSettings,
        public_url: str,
    ):
        from mcp.server.auth.provider import AccessToken

        if self.active is not True:
            return None
        if not hmac.compare_digest(self.iss, oauth.issuer_url):
            return None
        if not hmac.compare_digest(self.sub, oauth.tenant_subject):
            return None
        audiences = self.audiences()
        if not any(
            hmac.compare_digest(audience, public_url) for audience in audiences
        ):
            return None
        if not isinstance(self.exp, int) or self.exp <= int(time.time()):
            return None
        scopes = tuple(self.scope.split())
        if not set(oauth.required_scopes).issubset(scopes):
            return None
        if not isinstance(self.client_id, str) or not self.client_id:
            return None
        return AccessToken(
            token=token,
            client_id=self.client_id,
            scopes=list(scopes),
            expires_at=self.exp,
            resource=public_url,
            subject=oauth.tenant_subject,
            claims={
                "iss": oauth.issuer_url,
                "aud": list(audiences),
                "tenant_subject": oauth.tenant_subject,
            },
        )
