"""Headless Qt invariant tests for ZMQServerManagerWidget remote host switching."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QApplication
from formbridge.remote_host import (
    DiscoveryUnanswered,
    HeldHostRow,
    LocalHostRow,
    PeersFoundAnswer,
)
from pyqt_reactive.theming import ColorScheme
from zmqruntime import TransportMode
from zmqruntime.remote_access import (
    HttpsEndpoint,
    PeerHoldsService,
    PeerNode,
    ReachedRoute,
    ResolvedRoute,
    UiConnectionProfile,
    UiCredential,
    UnrecordedIssue,
)

from dataclasses import dataclass
from typing import ClassVar

from arraypipe.application import Application, SourceCheckout
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.qt.config import ProgressUIConfig
from arraypipe.qt.widgets.shared.zmq_server_manager import ZMQServerManagerWidget
from arraypipe.util.import_authority import RuntimeImportAuthority
from zmqruntime.config import NonBlankString


from arraypipe.mcp.kernel_smoke_app import ArrayPipeSmokeImportAuthority


@dataclass(frozen=True, slots=True)
class _DemoHostZMQConfig(CheckoutZMQConfig):
    default_port: int = 17777
    transport_mode: TransportMode = TransportMode.TCP
    ipc_socket_prefix: NonBlankString = "arraypipe_host_test"
    app_name: NonBlankString = "arraypipe_host_test"
    socket_root_env: ClassVar[str] = "ARRAYPIPE_HOST_TEST_SOCKET_ROOT"
    socket_root_dir_name: ClassVar[str] = ".arraypipe_host_test"
    import_authority: ClassVar[type[RuntimeImportAuthority]] = ArrayPipeSmokeImportAuthority


class _DemoHostSwitcherApp(Application):
    name = "arraypipe_host_test"
    display_name = "ArrayPipe Host Test"
    version = "0.51.0"
    distribution = SourceCheckout()
    zmq_config = _DemoHostZMQConfig()
    function_library_package = "arraypipe"
    native_function_package = "arraypipe"
    execution_launcher_module = "arraypipe"


def _sample_profile(*, host: str, route_ip: str = "") -> UiConnectionProfile:
    route = ReachedRoute(address=route_ip) if route_ip else ResolvedRoute()
    return UiConnectionProfile(
        endpoint=HttpsEndpoint.from_url_text(f"https://{host}:8443/mcp"),
        credential=UiCredential(
            grant_id="grant1234",
            namespace="arraypipe_host_test",
            expires_at=4_000_000_000.0,
            issued=UnrecordedIssue(),
            token="secret-token-value",
        ),
        route=route,
    )


def test_zmq_server_manager_host_switching_round_trips_local_and_remote_profiles(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    _DemoHostSwitcherApp.activate()
    _qapp = QApplication.instance() or QApplication([])

    local_cfg = CheckoutZMQConfig(
        default_port=17777,
        client_host="127.0.0.1",
        transport_mode=TransportMode.TCP,
        ipc_socket_prefix="arraypipe_host_test",
    )
    widget = ZMQServerManagerWidget(
        ports_to_scan=[17777],
        config=local_cfg,
        progress_config=ProgressUIConfig(),
        color_scheme=ColorScheme(),
    )
    try:
        assert widget._scan_service.host == "127.0.0.1"

        # 1. HeldHostRow with ReachedRoute retargets scan authority to pinned route IP over TCP
        pinned_profile = _sample_profile(host="gpu-box.tailnet.ts.net", route_ip="100.64.10.22")
        held_path = widget.host_picker.profile_store().hold_for_peer("gpu-box", "100.64.10.22", pinned_profile)
        widget.host_picker.open_host(
            HeldHostRow(
                path=held_path,
                profile=UiConnectionProfile.read(held_path),
                default_label="gpu-box",
            )
        )
        assert widget._scan_service.host == "100.64.10.22"
        assert widget._scan_service.transport_mode == TransportMode.TCP

        # 2. LocalHostRow restores local CheckoutZMQConfig scan target
        widget.host_picker.open_host(LocalHostRow(title="This machine"))
        assert widget._scan_service.host == "127.0.0.1"

        # 3. ResolvedRoute profile retargets scan authority to endpoint DNS hostname
        dns_profile = _sample_profile(host="cluster-head.example.org")
        dns_path = widget.host_picker.profile_store().hold_profile(dns_profile)
        widget.host_picker.open_held_profile(dns_path)
        assert widget._scan_service.host == "cluster-head.example.org"

        # 4. DiscoveryAnswer updates inline QtHostSwitcher cleanly
        peer = PeerHoldsService(
            peer=PeerNode(name="lab-a100", address="100.64.10.99"),
            unit_count=2,
            unit_label="live servers",
        )
        widget.host_picker.found_peers = (peer,)
        widget.host_picker._apply_discovery_answer(PeersFoundAnswer(found=(peer,)))
        widget.host_picker._apply_discovery_answer(DiscoveryUnanswered(reason="tailscale offline"))
    finally:
        widget.cleanup()
