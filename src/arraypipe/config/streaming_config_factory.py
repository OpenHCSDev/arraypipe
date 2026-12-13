"""Shared behavior and utilities for concrete streaming configuration classes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields

from arraypipe.config.streaming_config_declarations import ViewerFamily
from polystore.streaming.viewer_transport import (
    ExplicitViewerTransportConfig,
    ViewerDisplayConfigABC,
    ViewerStreamBackendKwargs,
    ViewerStreamMessageContext,
    ViewerStreamProducer,
    ViewerStreamRequest,
    ViewerStreamSource,
    ViewerStreamSourceIdentity,
    ViewerStreamSourceMetadata,
)
from zmqruntime.config import ZMQConfig
from zmqruntime.messages import WireMessage
from zmqruntime.viewer_protocol import ViewerTransportEndpoint


@dataclass(frozen=True)
class StreamingViewerSurface:
    """Viewer runtime, display, and source surface for one viewer stream."""

    runtime_config: StreamingViewerRuntimeConfig
    display_config: ViewerDisplayConfigABC
    source: ViewerStreamSourceIdentity

    def viewer_stream_request(
        self,
        *,
        producer: ViewerStreamProducer,
        source_metadata: ViewerStreamSourceMetadata,
        message_context: ViewerStreamMessageContext,
    ) -> ViewerStreamRequest:
        return ViewerStreamRequest.from_message_context(
            message_context=message_context,
            viewer_transport=self.runtime_config.transport_endpoint,
            display_config=self.display_config,
            source=ViewerStreamSource(
                identity=self.source,
                metadata=source_metadata,
            ),
            producer=producer,
            transport_config=ExplicitViewerTransportConfig(
                self.runtime_config.transport_config
            ),
        )

    def viewer_backend_kwargs(
        self,
        *,
        producer: ViewerStreamProducer,
        source_metadata: ViewerStreamSourceMetadata,
        message_context: ViewerStreamMessageContext,
    ) -> ViewerStreamBackendKwargs:
        return ViewerStreamBackendKwargs(
            self.viewer_stream_request(
                producer=producer,
                source_metadata=source_metadata,
                message_context=message_context,
            )
        )


@dataclass(frozen=True, slots=True)
class ViewerProcessLaunchConfig(WireMessage):
    """Process-global settings that must exist before viewer construction.

    Its declared fields are its wire spelling on the viewer control boundary.
    """

    qt_font_dpi: int | None = None
    listen_host: str = "127.0.0.1"

    def __post_init__(self) -> None:
        if not self.listen_host.strip():
            raise ValueError("Viewer listen host must not be blank.")
        if isinstance(self.qt_font_dpi, bool) or not isinstance(
            self.qt_font_dpi, int | None
        ):
            raise TypeError("Viewer Qt font DPI must be an integer or None.")
        if self.qt_font_dpi is not None and self.qt_font_dpi <= 0:
            raise ValueError("Viewer Qt font DPI must be positive when provided.")

    def matches_existing_viewer(
        self,
        active: ViewerProcessLaunchConfig,
        *,
        owns_process: bool,
    ) -> bool:
        """Require local bind policy only for a process this lifecycle owns.

        An externally owned viewer's listen interface is not a client launch
        setting: accepting its connection must not request a rebind/restart.
        """

        return self.qt_font_dpi == active.qt_font_dpi and (
            not owns_process or self.listen_host == active.listen_host
        )

    @classmethod
    def from_wire_mapping(
        cls,
        payload: Mapping[str, object],
    ) -> ViewerProcessLaunchConfig:
        """Rehydrate an exact launch declaration: every declared field is required."""

        missing = tuple(name.name for name in fields(cls) if name.name not in payload)
        if missing:
            raise KeyError(f"Viewer process-launch declaration is missing {missing!r}.")
        return cls.from_dict(payload)


@dataclass(frozen=True, slots=True)
class StreamingViewerRuntimeConfig:
    """Concrete runtime objects shared by viewer lifecycle and backend dispatch."""

    transport_endpoint: ViewerTransportEndpoint
    persistent: bool
    viewer_family: type[ViewerFamily]
    transport_config: ZMQConfig
    display_enabled: bool = True
    scope_accent_color: str | None = None
    process_launch: ViewerProcessLaunchConfig = field(
        default_factory=ViewerProcessLaunchConfig
    )


