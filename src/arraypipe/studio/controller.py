"""Toolkit-neutral ``SourceDocument`` <-> ``ObjectState`` Studio & ``HostPickerHost`` controller.

Shared across ArrayPipe applications (OpenHCS, personal-model, DQDock) so any
``pycodify.SourceDocument`` subclass gets zero-``exec`` Python round-trip, reactive
``ObjectState`` provenance, and nominal ``EndpointConnectionSpec`` host retargeting.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Generic, TypeVar

from formbridge.connection import EndpointConnectionSpec
from formbridge.forms.declared_fields import resolve_annotated
from formbridge.forms.parameter_form_service import ParameterFormService
from formbridge.remote_host import (
    HeldHostRow,
    HostChoiceRow,
    HostConnectDecision,
    HostPickerHost,
    LocalHostRow,
    host_connect_decision,
)
from metaclass_registry.mro_dispatch import MroDispatch, handles
from objectstate import ObjectState, semantic_values_equal, set_base_config_type
from objectstate.config import get_base_config_type
from pycodify import SourceDocument
from zmqruntime import TransportEndpoint, TransportMode
from zmqruntime.remote_access import (
    AskedPeerProfile,
    DiscoveredPeer,
    HeldUiProfiles,
    UiConnectionProfile,
)

DEFAULT_STUDIO_STREAM_HOST = "127.0.0.1"
DEFAULT_STUDIO_STREAM_PORT = 7791

DocT = TypeVar("DocT", bound=SourceDocument)


def resolve_endpoint_for_host(
    host: str,
    port: int,
    *,
    force_remote: bool = False,
    default_host: str = DEFAULT_STUDIO_STREAM_HOST,
) -> TransportEndpoint:
    clean_host = host.strip() or default_host
    is_local = not force_remote and TransportMode.TCP.declaration.endpoint_is_local(
        clean_host, int(port)
    )
    mode = TransportMode.IPC if is_local else TransportMode.TCP
    return TransportEndpoint(host=clean_host, port=int(port), transport_mode=mode)


class SourceDocumentController(Generic[DocT]):
    """Reactive controller synchronizing ``ObjectState[DocT]`` with zero-``exec`` ``pycodify`` source."""

    SCRIPT_HEADER: ClassVar[str] = "# Executable Python workflow (pycodify SourceDocument)"

    def __init__(
        self,
        document_type: type[DocT],
        initial: DocT | None = None,
        *,
        script_header: str = "",
    ) -> None:
        self.document_type = document_type
        self.script_header = script_header or type(self).SCRIPT_HEADER
        try:
            get_base_config_type()
        except RuntimeError:
            set_base_config_type(self.document_type)
        self.form_service = ParameterFormService()
        self.state = ObjectState(initial or self.document_type())
        self._listeners: list[Callable[[DocT], None]] = []
        self.state.on_resolved_changed(self._dispatch_change)

    def _dispatch_change(self, _changed_paths: set[str]) -> None:
        doc = self.current_document()
        for callback in tuple(self._listeners):
            callback(doc)

    def on_document_changed(self, callback: Callable[[DocT], None]) -> None:
        self._listeners.append(callback)

    def off_document_changed(self, callback: Callable[[DocT], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)

    def current_document(self) -> DocT:
        return self.state.to_resolved_object()  # type: ignore[return-value]

    def to_python_script(self) -> str:
        return self.current_document().to_source(
            header=self.script_header,
            clean_mode=True,
        )

    def apply_python_script(self, source: str) -> DocT:
        parsed = self.document_type.from_source(source)
        current = self.current_document()
        for field_meta in self.document_type.assignment_fields():
            new_val = object.__getattribute__(parsed, field_meta.name)
            old_val = object.__getattribute__(current, field_meta.name)
            if not semantic_values_equal(new_val, old_val):
                self.state.update_parameter(field_meta.name, new_val)
        return self.current_document()

    def reset_defaults(self) -> DocT:
        defaults = self.document_type()
        for field_meta in self.document_type.assignment_fields():
            self.state.update_parameter(
                field_meta.name,
                object.__getattribute__(defaults, field_meta.name),
            )
        return self.current_document()


class _EndpointHostChoiceApplier(MroDispatch):
    """Nominal MRO dispatch mapping ``HostChoiceRow`` subtypes onto ``EndpointStateHostController``."""

    @handles(LocalHostRow)
    def _select_local(self, choice: LocalHostRow, host_ctrl: EndpointStateHostController) -> None:
        host_ctrl.retarget_stream_endpoint(
            host_ctrl.default_host,
            host_ctrl.default_port,
            force_remote=False,
            label=choice.label(),
        )

    @handles(HeldHostRow)
    def _select_held(self, choice: HeldHostRow, host_ctrl: EndpointStateHostController) -> None:
        endpoint = choice.profile.endpoint
        host_ctrl.retarget_stream_endpoint(
            str(endpoint.url.host),
            int(endpoint.url.port),
            force_remote=True,
            label=choice.label(),
        )


_ENDPOINT_HOST_CHOICE_APPLIER = _EndpointHostChoiceApplier()


def _discover_endpoint_field_prefix(state: ObjectState) -> str:
    """Locate a declared ``EndpointConnectionSpec`` field on ``state`` nominally by type."""
    for path, decl in state.parameter_structure.declarations.items():
        if "." not in path and resolve_annotated(decl.param_type) is EndpointConnectionSpec:
            return path
    return ""


class EndpointStateHostController(HostPickerHost):
    """Toolkit-neutral ``HostPickerHost`` retargeting a declared ``EndpointConnectionSpec`` on ``ObjectState``."""

    def __init__(
        self,
        state: ObjectState,
        *,
        service_namespace: str,
        profiles_dir: Path | None = None,
        default_host: str = DEFAULT_STUDIO_STREAM_HOST,
        default_port: int = DEFAULT_STUDIO_STREAM_PORT,
    ) -> None:
        self.state = state
        self.service_namespace = service_namespace
        self.default_host = default_host
        self.default_port = int(default_port)
        self._endpoint_prefix = _discover_endpoint_field_prefix(state)
        self._profiles = HeldUiProfiles(
            service_namespace=service_namespace,
            state_root=profiles_dir,
        )
        self.clipboard_text = ""
        ep = self._current_endpoint()
        self.last_status = f"Connected to This machine ({ep.host}:{ep.port} · {ep.transport_mode.value})"

    def profile_store(self) -> HeldUiProfiles:
        return self._profiles

    def copy_to_clipboard(self, text: str) -> None:
        self.clipboard_text = text
        self.last_status = f"Copied remediation command ({len(text)} chars)"

    def paste_profile(self, accept_json: Callable[[str], object]) -> None:
        del accept_json
        self.last_status = "Paste UiConnectionProfile JSON to trust remote peer"

    def open_held_profile(self, path: Path) -> None:
        profile = UiConnectionProfile.read(path)
        self.retarget_stream_endpoint(
            str(profile.endpoint.url.host),
            int(profile.endpoint.url.port),
            force_remote=True,
            label=f"Held profile {path.name}",
        )

    def show_host_warning(self, message: str, title: str = "Remote Host") -> None:
        self.last_status = f"{title}: {message}" if title else message

    def open_host(self, choice: HostChoiceRow) -> None:
        _ENDPOINT_HOST_CHOICE_APPLIER.dispatch_sync(choice, self)

    def ask_peer_for_profile(self, found: DiscoveredPeer) -> None:
        asked = found.ask_profile(self.service_namespace)
        decision = host_connect_decision(asked, self)
        self.last_status = decision.summary

    def _current_endpoint(self) -> TransportEndpoint:
        if self._endpoint_prefix:
            resolved = self.state.get_resolved_value(self._endpoint_prefix)
            if type(resolved) is EndpointConnectionSpec:
                port = int(resolved.port or self.default_port)
                force_remote = resolved.transport_mode == TransportMode.TCP
                return resolve_endpoint_for_host(
                    str(resolved.host),
                    port,
                    force_remote=force_remote,
                    default_host=self.default_host,
                )
        return resolve_endpoint_for_host(
            self.default_host,
            self.default_port,
            force_remote=False,
            default_host=self.default_host,
        )

    def retarget_stream_endpoint(
        self,
        host: str,
        port: int,
        *,
        force_remote: bool,
        label: str,
    ) -> None:
        if self._endpoint_prefix:
            is_local = not force_remote and TransportMode.TCP.declaration.endpoint_is_local(
                host, int(port)
            )
            mode = TransportMode.IPC if is_local else TransportMode.TCP
            self.state.update_parameter(f"{self._endpoint_prefix}.host", host)
            self.state.update_parameter(f"{self._endpoint_prefix}.port", int(port))
            self.state.update_parameter(f"{self._endpoint_prefix}.transport_mode", mode)
        ep = self._current_endpoint()
        self.last_status = f"Connected to {label} ({ep.host}:{ep.port} · {ep.transport_mode.value})"


class SourceDocumentStudioUiMixin:
    """Shared action & codegen sync behavior mixed into Qt and Textual ``SourceDocument`` Studios."""

    controller: SourceDocumentController[SourceDocument]
    host_controller: EndpointStateHostController

    @abstractmethod
    def current_script_editor_text(self) -> str:
        """Read current Python source from the frontend's code editor widget."""

    @abstractmethod
    def set_script_editor_text(self, source: str) -> None:
        """Write updated Python source into the frontend's code editor widget."""

    @abstractmethod
    def set_status_banner(self, message: str) -> None:
        """Display a transient status or validation message."""

    def sync_view_from_state(self) -> None:
        self.set_script_editor_text(self.controller.to_python_script())
        if self.host_controller.last_status:
            self.set_status_banner(self.host_controller.last_status)

    def apply_editor_script(self) -> bool:
        try:
            self.controller.apply_python_script(self.current_script_editor_text())
        except ValueError as exc:
            self.set_status_banner(f"Script refusal: {exc}")
            return False
        self.sync_view_from_state()
        self.set_status_banner(
            f"Applied Python workflow ({self.controller.document_type.__name__})"
        )
        return True

    def reset_studio_defaults(self) -> None:
        self.controller.reset_defaults()
        self.sync_view_from_state()
        self.set_status_banner(
            f"Reset {self.controller.document_type.__name__} to declared defaults"
        )
