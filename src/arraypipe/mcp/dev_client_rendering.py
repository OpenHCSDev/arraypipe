"""Shared rendering contracts for the Arraypipe MCP dev client.

Every compact renderer is an ``McpDevOutputRenderer`` keyed by the output DTO
it presents. The base decodes the framed tool batch once, renders the decoded
payload through the renderer registered for its type, and appends the payload's
warnings and the batch diagnostics. Renderers read DTO attributes only.
"""
from __future__ import annotations


import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import ClassVar, Generic, TypeAlias, TypeVar, cast

from arraypipe.mcp.dev_client_models import McpDevToolBatchResponse
from arraypipe.mcp.dev_client_wire_models import McpDevTransportFailure
from arraypipe.mcp.dev_client_render_options import (
    McpDevOutputRenderOptions,
    PresentationValue,
)
from metaclass_registry import AutoRegisterMeta
from metaclass_registry.own_declarations import OwnDeclarations
from python_introspect import JsonValue, to_jsonable

from formbridge.contracts import AgentError, AgentWarning
from arraypipe.mcp.dev_client_renderers import ensure_dev_client_renderers_registered


def payload_warnings(value: object) -> tuple[AgentWarning, ...]:
    """Collect the declared warnings carried anywhere in a decoded payload."""
    if isinstance(value, AgentWarning):
        return (value,)
    if isinstance(value, list | tuple):
        return tuple(warning for item in value for warning in payload_warnings(item))
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(
            warning
            for declaration in fields(value)
            for warning in payload_warnings(getattr(value, declaration.name))
        )
    return ()


McpDevOutputRendererKey: TypeAlias = type
RenderOptionsT = TypeVar("RenderOptionsT", bound=McpDevOutputRenderOptions)


def mcp_dev_output_renderer_key(
    name: str,
    renderer_type: type[OwnDeclarations],
) -> McpDevOutputRendererKey | None:
    """A renderer registers the output contract its own class body declares."""
    del name
    declared_output_contract = next(
        (
            declared
            for _, declared in renderer_type.own_declarations(
                "output_contract", (renderer_type,)
            )
        ),
        None,
    )
    if isinstance(declared_output_contract, type):
        return declared_output_contract
    return None


class McpDevBatchResponseRenderer(ABC, Generic[RenderOptionsT]):
    """Compact renderer presenting a decoded multi-tool batch response."""

    render_options_type: ClassVar[type[McpDevOutputRenderOptions]] = (
        McpDevOutputRenderOptions
    )

    @classmethod
    def render(cls, response, options: McpDevOutputRenderOptions | None = None) -> str:
        decoded = McpDevToolBatchResponse.for_rendering(response)
        resolved_options = cast(
            RenderOptionsT,
            cls.render_options_type()
            if options is None or not isinstance(options, cls.render_options_type)
            else options,
        )
        return cls.render_batch(decoded, resolved_options)

    @classmethod
    @abstractmethod
    def render_batch(
        cls,
        decoded: McpDevToolBatchResponse,
        options: RenderOptionsT,
    ) -> str:
        """Render one decoded multi-tool batch response."""


class McpDevOutputRenderer(
    OwnDeclarations, Generic[RenderOptionsT], metaclass=AutoRegisterMeta
):
    """Compact renderer registered for one agent output DTO.

    ``render`` is the single ingress: it decodes the batch, renders the first
    decoded payload with the renderer registered for that payload's type (or
    ``unavailable_summary`` when the call produced none), then appends the
    payload's warnings and the batch's errors. Subclasses implement only
    ``render_payload`` over their DTO.
    """

    __registry__: ClassVar[
        dict[McpDevOutputRendererKey, type[McpDevOutputRenderer]]
    ] = {}
    __registry_key__ = "renderer_key"
    __key_extractor__ = mcp_dev_output_renderer_key
    __skip_if_no_key__ = True

    renderer_key: ClassVar[McpDevOutputRendererKey | None] = None
    output_contract: ClassVar[type | None] = None
    render_options_type: ClassVar[type[McpDevOutputRenderOptions]] = (
        McpDevOutputRenderOptions
    )
    unavailable_summary: ClassVar[str] = "Result: <unavailable>"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # AutoRegisterMeta prefers an explicit (including inherited) key. A
        # child registers its own declaration, never its parent's key.
        cls.renderer_key = mcp_dev_output_renderer_key(cls.__name__, cls)

    @classmethod
    def for_output_contract(
        cls,
        output_contract: type,
    ) -> type[McpDevOutputRenderer] | None:
        ensure_dev_client_renderers_registered()
        return next(
            (cls.__registry__[owner] for owner in output_contract.__mro__ if owner in cls.__registry__),
            None,
        )

    @classmethod
    def render(cls, response, options: McpDevOutputRenderOptions | None = None) -> str:

        decoded = McpDevToolBatchResponse.for_rendering(response)
        payload = next(
            (result.first_decoded_payload() for result in decoded.results), None
        )
        lines = [
            cls.unavailable_summary
            if payload is None
            else cls.render_payload_value(
                payload, cls.render_options_type() if options is None else options
            )
        ]
        lines.extend(cls.diagnostic_lines(decoded.diagnostic_errors()))
        return "\n".join(lines)

    @classmethod
    def render_payload(cls, payload, options: RenderOptionsT) -> str:
        raise NotImplementedError(f"{cls.__name__} declares no payload presentation.")

    @classmethod
    def render_payload_value(cls, payload, options: McpDevOutputRenderOptions) -> str:
        """Render one decoded payload by its own type, with its warnings."""
        renderer_type = McpDevOutputRenderer.for_output_contract(type(payload))
        if renderer_type is None:
            raise TypeError(f"No renderer declared for {type(payload).__name__}")
        if not isinstance(options, renderer_type.render_options_type):
            options = renderer_type.render_options_type()
        warnings = renderer_type.presented_warnings(payload, options)
        return "\n".join(
            (
                renderer_type.render_payload(payload, options),
                *(
                    ("Warnings:", *diagnostic_lines(warnings))
                    if warnings
                    else ()
                ),
            )
        )

    @classmethod
    def presented_warnings(
        cls, payload, options: RenderOptionsT
    ) -> tuple[AgentWarning, ...]:
        """The payload warnings this presentation shows (all, by default)."""
        del options
        return payload_warnings(payload)

    @staticmethod
    def diagnostic_lines(
        errors: Iterable[AgentError | McpDevTransportFailure],
    ) -> tuple[str, ...]:
        errors = tuple(errors)
        return ("Errors:", *diagnostic_lines(errors)) if errors else ()

    # Shared text vocabulary for presenting DTO attribute values.

    @staticmethod
    def text(value: object, *, absent_text: str = "<none>") -> str:
        if value is None:
            return absent_text
        if isinstance(value, Enum | AutoRegisterMeta):
            return str(to_jsonable(value))
        return str(value)

    @staticmethod
    def quoted(value: object) -> str:
        if value is None:
            return "<none>"
        return json.dumps(str(value))

    @staticmethod
    def sequence_text(values: Iterable[object]) -> str:
        items = tuple(values)
        if not items:
            return "<none>"
        return ",".join(McpDevOutputRenderer.text(item) for item in items)

    @staticmethod
    def json_text(value: object) -> str:
        if value is None:
            return "<none>"
        return json.dumps(to_jsonable(value), sort_keys=True)

    @classmethod
    def json_value_count(cls, value: JsonValue) -> int:
        """Count preview scalars in the declared dynamic JSON value algebra."""
        if isinstance(value, list | tuple):
            return sum(cls.json_value_count(item) for item in value)
        if isinstance(value, Mapping):
            return sum(cls.json_value_count(item) for item in value.values())
        return 0 if value is None else 1

    @staticmethod
    def optional_lines(
        value: PresentationValue | None,
        render_lines: Callable[[PresentationValue], Sequence[str]],
    ) -> Sequence[str]:
        """Compose a nullable declared fact without repeating omission policy.

        None is the native absence fact; false, zero and empty strings remain
        present. Members own only the presentation of a present value.
        """
        return () if value is None else render_lines(value)


def diagnostic_lines(errors) -> tuple[str, ...]:
    """Group declared errors or warnings by message, showing at most three."""
    grouped_codes: dict[str, list[str]] = {}
    grouped_hints: dict[str, list[str]] = {}
    for error in errors:
        message = error.message
        hint = error.hint
        codes = grouped_codes.setdefault(message, [])
        if error.code not in codes:
            codes.append(error.code)
        hints = grouped_hints.setdefault(message, [])
        if hint is not None and json.dumps(str(hint)) not in hints:
            hints.append(json.dumps(str(hint)))

    lines: list[str] = []
    for message, codes in tuple(grouped_codes.items())[:3]:
        line = f"- {', '.join(codes)}: {message}"
        hint_texts = grouped_hints[message]
        if len(hint_texts) == 1:
            line += f" hint={hint_texts[0]}"
        elif len(hint_texts) > 1:
            line += f" hints={len(hint_texts)} distinct; pass --json for details"
        lines.append(line)
    remaining_group_count = len(grouped_codes) - len(lines)
    if remaining_group_count > 0:
        lines.append(f"... {remaining_group_count} more diagnostics")
    return tuple(lines)


