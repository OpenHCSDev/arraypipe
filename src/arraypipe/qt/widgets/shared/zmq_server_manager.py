"""ArrayPipe thin wrapper over generic ZMQ server browser widget."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from arraypipe.config.streaming_config_declarations import ViewerFamily
from formbridge.bridge.contracts import UiLiveOverviewWidget
from formbridge.bridge.dto import (
    UiLiveOverviewItem,
    UiLiveOverviewMetric,
    UiLiveOverviewSection,
    UiLiveOverviewSeverity,
)
from formbridge.services.tree_item_key import EndpointPortProviderABC
from formbridge.services.zmq_server_info import BaseServerInfo
from formbridge.services.zmq_server_scan_service import (
    EndpointObservationSnapshot,
    StartingEndpointObservation,
    ZMQServerScanService,
)
from pyqt_reactive.theming import ColorScheme
from pyqt_reactive.widgets.shared import (
    TreeSyncAdapter,
    ZMQServerBrowserWidgetABC,
)
from formbridge.remote_host import (
    DiscoveryAnswer,
    DiscoveryUnanswered,
    HeldHostRow,
    HostChoiceRow,
    LocalHostRow,
    PeersFoundAnswer,
)
from metaclass_registry.mro_dispatch import MroDispatch, handles
from objectstate import spawn_thread_with_context
from pyqt_reactive.widgets.shared.remote_host_switcher import QtHostPickerHost
from pyqt_reactive.widgets.shared.zmq_server_browser_widget import (
    EndpointStartupTreeItemPresentation,
)
from zmqruntime import TransportMode
from zmqruntime.remote_access import (
    AskedPeerProfile,
    DiscoveredPeer,
    EndpointRoute,
    HeldUiProfiles,
    ReachedRoute,
    ResolvedRoute,
    TailnetPeerDiscovery,
    UiConnectionProfile,
)
from arraypipe.application import Application
from PySide6.QtCore import QMetaObject, QObject, Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import QTreeWidgetItem
from zmqruntime.progress import EventRegistryMutation
from zmqruntime.viewer_state import ViewerState, ViewerStateManager

from arraypipe.agent.services.viewer_endpoint_discovery import (
    discover_viewer_endpoints,
)
from arraypipe.authoring.ui_identities import ZmqServerManagerWindowIdentity
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.progress.registry import registry
from arraypipe.progress.types import ProgressEvent, as_execution_server_info
from arraypipe.qt.config import ProgressUIConfig
from collections.abc import Sequence
from pathlib import Path
from formbridge.services.zmq_server_info import ExecutionServerInfo
from arraypipe.progress.runtime_tree_nodes import (
    RuntimeTreeNode,
    RuntimeTreeProjection,
)
from collections.abc import Callable, Mapping
from pyqt_reactive.widgets.shared import TreeNode
from zmqruntime.messages import QueuedExecutionInfo, RunningExecutionInfo
from arraypipe.progress.execution_runtime_projection import (
    build_execution_runtime_projection,
)
from arraypipe.progress.runtime_tree import RuntimeTreeProjectionBuilder
from functools import singledispatchmethod
from formbridge.services.zmq_server_info import (
    GenericServerInfo,
    ViewerServerInfo,
)
from arraypipe.progress.execution_runtime_projection import ExecutionRuntimeProjection


@dataclass(frozen=True)
class ExecutionServerSummary:
    """Derived status for execution-server top-level row."""

    status_text: str
    info_text: str


def summarize_execution_server(
    projection: ExecutionRuntimeProjection,
) -> ExecutionServerSummary:
    dataset_count = len(projection.by_subject_latest)
    if dataset_count == 0:
        return ExecutionServerSummary(status_text="✅ Idle", info_text="")

    parts = projection.count_status_labels()
    status_text = ", ".join(parts) if parts else "✅ Idle"
    info_text = f"Avg: {projection.overall_percent:.1f}% | {dataset_count} datasets"
    return ExecutionServerSummary(status_text=status_text, info_text=info_text)





class ProgressTreeNodeConverter:
    """Convert core runtime tree nodes to PyQt-reactive TreeNode records."""

    def to_tree_node(self, node: RuntimeTreeNode) -> TreeNode:
        return TreeNode(
            node_id=node.node_id,
            node_type=node.node_type,
            label=node.label,
            status=node.status,
            info=node.info,
            children=[self.to_tree_node(child) for child in node.children],
        )

    def to_tree_nodes(self, nodes: Sequence[RuntimeTreeNode]) -> list[TreeNode]:
        return [self.to_tree_node(node) for node in nodes]


class ProgressTreeBuilder:
    """PyQt-facing adapter over the authoritative core runtime tree projection."""

    def __init__(
        self,
        *,
        projection_builder: RuntimeTreeProjectionBuilder | None = None,
        node_converter: ProgressTreeNodeConverter | None = None,
    ) -> None:
        self.projection_builder = projection_builder or RuntimeTreeProjectionBuilder()
        self.node_converter = node_converter or ProgressTreeNodeConverter()

    def build_projection(
        self,
        *,
        executions: Mapping[str, Sequence[ProgressEvent]],
        running_executions: Sequence[RunningExecutionInfo],
        queued_executions: Sequence[QueuedExecutionInfo],
        get_subject_name: Callable[[str, str | None], str],
    ) -> RuntimeTreeProjection:
        events_snapshot = {
            execution_id: list(events) for execution_id, events in executions.items()
        }
        runtime_projection = build_execution_runtime_projection(
            events_snapshot,
            running_executions=running_executions,
            queued_executions=queued_executions,
        )
        return self.projection_builder.build(
            executions=executions,
            get_subject_name=get_subject_name,
            runtime_projection=runtime_projection,
        )


__all__ = (
    "ProgressTreeBuilder",
    "ProgressTreeNodeConverter",
)



logger = logging.getLogger(__name__)


def _execution_subject_name(subject_id: str, exec_id: str | None = None) -> str:
    dataset_leaf = Path(subject_id).name
    if exec_id:
        return f"{dataset_leaf} ({exec_id[:8]})"
    return dataset_leaf




@dataclass(frozen=True, slots=True)
class LaunchingViewerServerInfo(EndpointPortProviderABC):
    """Typed Qt row payload for a viewer that has not answered PING yet."""

    endpoint_port: int
    viewer_family: type[ViewerFamily]
    queued_images: int

    @property
    def port(self) -> int:
        """Return the viewer endpoint port."""
        return self.endpoint_port


logger = logging.getLogger(__name__)



class _ProfileRouteScanTarget(MroDispatch):
    """Nominal ``EndpointRoute`` -> scan host projection."""

    @classmethod
    def host_for(cls, profile: UiConnectionProfile) -> str:
        route: EndpointRoute = profile.route
        handler = cls.handler_for(type(route))
        resolved_host: str = handler(_PROFILE_ROUTE_SCAN_TARGET, route, profile)
        return resolved_host

    @handles(ResolvedRoute)
    def resolved_dns_host(
        self,
        _route: ResolvedRoute,
        profile: UiConnectionProfile,
    ) -> str:
        return profile.endpoint.host

    @handles(ReachedRoute)
    def pinned_route_address(
        self,
        route: ReachedRoute,
        _profile: UiConnectionProfile,
    ) -> str:
        return str(route.address)


_PROFILE_ROUTE_SCAN_TARGET = _ProfileRouteScanTarget()


class _ManagerHostSelection(MroDispatch):
    """Nominal ``HostChoiceRow`` dispatch retargeting ``ZmqManagerHostPicker``."""

    @classmethod
    def apply(cls, choice: HostChoiceRow, picker: ZmqManagerHostPicker) -> None:
        handler = cls.handler_for(type(choice))
        handler(_MANAGER_HOST_SELECTION, choice, picker)

    @handles(LocalHostRow)
    def select_local(
        self,
        _choice: LocalHostRow,
        picker: ZmqManagerHostPicker,
    ) -> None:
        picker.restore_local_scan_host()

    @handles(HeldHostRow)
    def select_held(
        self,
        choice: HeldHostRow,
        picker: ZmqManagerHostPicker,
    ) -> None:
        picker.open_connection_profile(choice.profile)


_MANAGER_HOST_SELECTION = _ManagerHostSelection()


class ZmqManagerHostPicker(QObject, QtHostPickerHost):
    """Dedicated ``QtHostPickerHost`` controller retargeting ``ZMQServerManagerWidget``."""

    _host_discovery_answered = Signal(object)
    _peer_profile_answered = Signal(object)

    def __init__(
        self,
        manager: ZMQServerManagerWidget,
        *,
        config: CheckoutZMQConfig,
        ports_to_scan: Sequence[int],
    ) -> None:
        super().__init__(manager)
        self._manager = manager
        self._local_zmq_config = config
        self._local_ports_to_scan = tuple(ports_to_scan)
        self._host_discovery_answered.connect(
            self._apply_discovery_answer,
            type=Qt.ConnectionType.QueuedConnection,
        )
        self._peer_profile_answered.connect(
            self._apply_asked_peer_profile,
            type=Qt.ConnectionType.QueuedConnection,
        )

    def set_local_declaration(
        self,
        *,
        config: CheckoutZMQConfig,
        ports_to_scan: Sequence[int],
    ) -> None:
        self._local_zmq_config = config
        self._local_ports_to_scan = tuple(ports_to_scan)

    def local_host_row(self) -> LocalHostRow:
        return self._manager.local_host_row(title=self.local_host_title)

    def _peer_discovery_service(self) -> TailnetPeerDiscovery:
        app_name = Application.active().name
        return TailnetPeerDiscovery(
            service_namespace=app_name,
            remote_cli=f"{app_name}-service",
            unit_label="live servers",
        )

    def profile_store(self) -> HeldUiProfiles:
        app = Application.active()
        return HeldUiProfiles(
            service_namespace=app.name,
            state_root=app.xdg_paths().config_dir() / "remote_connector",
        )

    def restore_local_scan_host(self) -> None:
        self._manager.replace_scan_declaration(
            scan_service=self._manager._execution_scan_service(self._local_zmq_config),
            ports_to_scan=list(self._local_ports_to_scan),
        )
        self.hide_active_switchers()

    def open_connection_profile(self, profile: UiConnectionProfile) -> None:
        target_host = _ProfileRouteScanTarget.host_for(profile)
        self._manager.switch_scan_host(
            host=target_host,
            ports_to_scan=list(self._local_ports_to_scan),
            transport_mode=TransportMode.TCP,
        )
        self.hide_active_switchers()

    def open_held_profile(self, path: Path) -> None:
        try:
            profile = UiConnectionProfile.read(path)
        except (OSError, ValueError) as error:
            self.show_host_warning(f"Could not read profile {path.name}: {error}")
            return
        self.open_connection_profile(profile)

    def open_host(self, choice: HostChoiceRow) -> None:
        _ManagerHostSelection.apply(choice, self)

    @Slot(object)
    def _apply_discovery_answer(self, answer: DiscoveryAnswer) -> None:
        self.discovery_answered(answer)

    @Slot(object)
    def _apply_asked_peer_profile(self, asked: AskedPeerProfile) -> None:
        self.present_asked_peer(asked)

    def discover_hosts(self) -> None:
        discovery = self._peer_discovery_service()

        def _probe_peers() -> None:
            try:
                found = discovery.discover()
            except (OSError, RuntimeError, ValueError) as error:
                self._host_discovery_answered.emit(DiscoveryUnanswered(reason=str(error)))
                return
            self.found_peers = found
            self._host_discovery_answered.emit(PeersFoundAnswer(found=found))

        spawn_thread_with_context(_probe_peers, name="zmq-host-discovery")

    def ask_peer_for_profile(self, found: DiscoveredPeer) -> None:
        discovery = self._peer_discovery_service()
        store = self.profile_store()

        def _request_offer() -> None:
            try:
                asked = discovery.ask_and_hold(found, store)
            except (OSError, RuntimeError, ValueError) as error:
                self._host_discovery_answered.emit(DiscoveryUnanswered(reason=str(error)))
                return
            self._peer_profile_answered.emit(asked)

        spawn_thread_with_context(_request_offer, name="zmq-peer-offer")


class ZMQServerManagerWidget(UiLiveOverviewWidget, ZMQServerBrowserWidgetABC):
    """ArrayPipe adapter for generic ZMQ browser UI + execution progress semantics."""

    _progress_registry_changed = Signal()

    def _schedule_orphan_viewer_sweep(self) -> None:
        """Report live viewer endpoints this process does not own once.

        Detached viewers outlive the desktop that spawned them, and this
        process's viewer registry starts empty, so a sweep at panel startup
        names every live foreign viewer instead of leaving them invisible.
        """

        import threading


        def _sweep() -> None:
            try:
                records = discover_viewer_endpoints()
            except (OSError, TimeoutError, LookupError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning("Viewer endpoint sweep failed: %s", exc)
                return
            for record in records:
                if record.owned:
                    continue
                logger.warning(
                    "Unowned live %s viewer on port %s (layers=%s, title=%r); "
                    "close it explicitly via viewer-endpoints + close-viewer "
                    "if it is orphaned.",
                    record.viewer_type,
                    record.port,
                    record.layer_count,
                    record.title,
                )

        threading.Thread(target=_sweep, daemon=True, name="viewer-sweep").start()

    @staticmethod
    def _execution_scan_service(
        config: CheckoutZMQConfig,
    ) -> ZMQServerScanService:
        """Project the endpoint declaration into the generic scanner."""

        return ZMQServerScanService(
            config=config,
            host=config.client_host,
            transport_mode=config.transport_mode,
            timeout_ms=config.server_scan_timeout_ms,
        )

    def __init__(
        self,
        ports_to_scan: list[int],
        config: CheckoutZMQConfig,
        progress_config: ProgressUIConfig,
        color_scheme: ColorScheme,
        title: str = "ZMQ Servers",
        parent=None,
    ):
        self.host_picker = ZmqManagerHostPicker(
            self,
            config=config,
            ports_to_scan=ports_to_scan,
        )
        super().__init__(
            ports_to_scan=ports_to_scan,
            title=title,
            color_scheme=color_scheme,
            scan_service=self._execution_scan_service(config),
            host_picker=self.host_picker,
            parent=parent,
        )

        def _manager_callback(_instance) -> None:
            try:
                QMetaObject.invokeMethod(
                    self,
                    "refresh_launching_viewers_only",
                    Qt.ConnectionType.QueuedConnection,
                )
            except RuntimeError as error:
                logger.debug("Viewer state callback invocation failed: %s", error)

        mgr = ViewerStateManager.get_instance()
        self._viewer_state_subscription = mgr.subscribe_state(_manager_callback)

        self._progress_tracker = registry()
        self._registry_subscription = self._progress_tracker.subscribe_mutations(
            self._on_registry_mutation
        )
        self._progress_dirty = False
        self._progress_config = progress_config

        self._tree_sync_adapter = TreeSyncAdapter()

        self._progress_tree_builder = ProgressTreeBuilder()
        self._log_warning = logger.warning

        self._schedule_orphan_viewer_sweep()

        # Coalesce progress events into redraws instead of polling while idle.
        self._progress_timer = QTimer()
        self._progress_timer.setSingleShot(True)
        self._progress_timer.timeout.connect(self._update_from_progress)
        self._progress_registry_changed.connect(
            self._queue_progress_refresh,
            type=Qt.ConnectionType.QueuedConnection,
        )

    def set_zmq_config(
        self,
        config: CheckoutZMQConfig,
        ports_to_scan: list[int],
    ) -> None:
        """Apply one resolved transport config to browser and progress clients."""

        self.host_picker.set_local_declaration(
            config=config,
            ports_to_scan=ports_to_scan,
        )
        self.replace_scan_declaration(
            scan_service=self._execution_scan_service(config),
            ports_to_scan=ports_to_scan,
        )

    def set_progress_config(self, config: ProgressUIConfig) -> None:
        """Apply the application progress coalescing rate."""

        self._progress_config = config

    def overview_sections(self) -> tuple[UiLiveOverviewSection, ...]:
        rows = tuple(
            self._overview_item_for_row(row_index)
            for row_index in range(self.server_tree.topLevelItemCount())
        )
        return (
            UiLiveOverviewSection(
                section_id=ZmqServerManagerWindowIdentity.require_value(),
                title=ZmqServerManagerWindowIdentity.require_title(),
                summary=f"{len(rows)} servers",
                metrics=(
                    UiLiveOverviewMetric(
                        key="servers",
                        label="servers",
                        value=str(len(rows)),
                    ),
                    UiLiveOverviewMetric(
                        key="ready",
                        label="ready",
                        value=str(self._ready_server_count()),
                    ),
                ),
                items=rows,
            ),
        )

    def _overview_item_for_row(self, row_index: int) -> UiLiveOverviewItem:
        item = self.server_tree.topLevelItem(row_index)
        ready = self._server_row_ready(item)
        return UiLiveOverviewItem(
            label=item.text(0),
            status=item.text(1),
            detail=item.text(2),
            severity=(
                UiLiveOverviewSeverity.INFO.value
                if ready
                else UiLiveOverviewSeverity.WARNING.value
            ),
            source_window_id=ZmqServerManagerWindowIdentity.require_value(),
        )

    def _ready_server_count(self) -> int:
        return sum(
            1
            for row_index in range(self.server_tree.topLevelItemCount())
            if self._server_row_ready(self.server_tree.topLevelItem(row_index))
        )

    def _server_row_ready(self, item: QTreeWidgetItem) -> bool:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        return isinstance(data, BaseServerInfo) and data.ready

    def populate_tree(
        self,
        parsed_servers: list[BaseServerInfo],
        startup_observations: tuple[StartingEndpointObservation, ...] = (),
    ) -> None:
        """Populate tree with servers, avoiding duplicates since tree.clear() is bypassed."""
        visible_ports = {info.port for info in parsed_servers}
        visible_ports.update(observation.port for observation in startup_observations)
        visible_ports.update(self._sync_launching_viewers(visible_ports))
        for observation in startup_observations:
            self._sync_startup_endpoint(observation)
        for server_info in parsed_servers:
            self._sync_server_item(server_info)
        self._remove_missing_server_rows(visible_ports)

    def _sync_launching_viewers(self, scanned_ports: set[int]) -> set[int]:
        manager = ViewerStateManager.get_instance()
        launching_viewers = {
            viewer.port: viewer
            for viewer in manager.list_viewers()
            if viewer.state == ViewerState.LAUNCHING
        }
        for port, viewer in launching_viewers.items():
            if port in scanned_ports:
                continue
            launching_info = LaunchingViewerServerInfo(
                endpoint_port=port,
                viewer_family=ViewerFamily.named(viewer.viewer_type),
                queued_images=viewer.queued_images,
            )
            viewer_type = launching_info.viewer_family.display_name
            queued = launching_info.queued_images
            info_text = f"{queued} images queued" if queued > 0 else "Starting..."
            item = self._find_existing_server_item(port)
            is_new = item is None
            if item is None:
                item = QTreeWidgetItem()
            item.setText(0, f"Port {port} - {viewer_type} Viewer")
            item.setText(1, "🚀 Launching")
            item.setText(2, info_text)
            item.setData(0, Qt.ItemDataRole.UserRole, launching_info)
            if is_new:
                self.server_tree.addTopLevelItem(item)
        return set(launching_viewers)

    def _remove_missing_server_rows(self, scanned_ports: set[int]) -> None:
        """Remove every endpoint row absent from the authoritative PONG snapshot."""
        for index in range(self.server_tree.topLevelItemCount() - 1, -1, -1):
            item = self.server_tree.topLevelItem(index)
            if item is None:
                continue
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(data, EndpointPortProviderABC) and data.port not in scanned_ports:
                self.server_tree.takeTopLevelItem(index)

    def _find_existing_server_item(self, port: int) -> QTreeWidgetItem | None:
        """Find existing server item by port."""
        for idx in range(self.server_tree.topLevelItemCount()):
            item = self.server_tree.topLevelItem(idx)
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(data, EndpointPortProviderABC) and data.port == port:
                return item
        return None

    def _sync_startup_endpoint(
        self,
        observation: StartingEndpointObservation,
    ) -> None:
        """Render a lifecycle-observed execution endpoint before PING is available."""

        item = self._find_existing_server_item(observation.port)
        if item is None:
            item = QTreeWidgetItem()
            self.server_tree.addTopLevelItem(item)
        item.setText(0, f"Port {observation.port} - Execution Server")
        observation.present(EndpointStartupTreeItemPresentation(item))
        item.setData(0, Qt.ItemDataRole.UserRole, observation)

    def _sync_server_item(self, server_info: BaseServerInfo) -> None:
        """Sync a server item - update existing or create new."""
        existing_item = self._find_existing_server_item(server_info.port)
        status_icon = "✅" if server_info.ready else "🚀"
        rendered_item = self._server_row_presenter_render_server(
            server_info, status_icon
        )

        if existing_item is not None:
            if rendered_item is not None:
                existing_item.setText(0, rendered_item.text(0))
                if as_execution_server_info(server_info) is None:
                    existing_item.setText(1, rendered_item.text(1))
                    existing_item.setText(2, rendered_item.text(2))
            existing_item.setData(0, Qt.ItemDataRole.UserRole, server_info)
            self._server_row_presenter_populate_server_children(
                server_info, existing_item
            )
            return

        if rendered_item is None:
            return

        rendered_item.setData(0, Qt.ItemDataRole.UserRole, server_info)
        self.server_tree.addTopLevelItem(rendered_item)
        self._server_row_presenter_populate_server_children(server_info, rendered_item)

    def render_endpoint_snapshot(
        self,
        snapshot: EndpointObservationSnapshot,
    ) -> None:
        """Render server rows without clearing the tree and causing flicker."""

        servers = [
            BaseServerInfo.from_response(response) for response in snapshot.responses
        ]
        self.populate_tree(
            servers,
            snapshot.startup_observations,
        )

    def periodic_domain_cleanup(self) -> None:
        removed = self._progress_tracker.cleanup_old_executions()
        if removed > 0:
            logger.info(f"Periodic cleanup: removed {removed} old completed executions")

    def on_browser_shown(self) -> None:
        return None

    def on_browser_hidden(self) -> None:
        return None

    def on_browser_cleanup(self) -> None:
        self._viewer_state_subscription.release()
        self._registry_subscription.release()

        if self._progress_timer is not None:
            self._progress_timer.stop()
            self._progress_timer.deleteLater()
            self._progress_timer = None

    def _on_registry_mutation(
        self,
        _mutation: EventRegistryMutation[ProgressEvent],
    ) -> None:
        """Queue registry-driven refresh onto the widget's Qt thread."""

        self._progress_registry_changed.emit()

    @Slot()
    def _queue_progress_refresh(self) -> None:
        self._progress_dirty = True
        if self._progress_timer is not None and not self._progress_timer.isActive():
            self._progress_timer.start(self._progress_config.update_interval_ms)

    @Slot()
    def _update_from_progress(self) -> None:
        """Render the latest coalesced progress snapshot."""
        if not self._progress_dirty:
            return
        self._progress_dirty = False
        try:
            for index in range(self.server_tree.topLevelItemCount()):
                item = self.server_tree.topLevelItem(index)
                if item is None:
                    continue
                execution_info = as_execution_server_info(
                    item.data(0, Qt.ItemDataRole.UserRole)
                )
                if execution_info is not None:
                    self._progress_renderer_update_execution_server_item(
                        item, execution_info
                    )
        except Exception:
            logger.exception("Error updating from progress")

    def _create_tree_item(
        self, display: str, status: str, info: str, data: BaseServerInfo
    ) -> QTreeWidgetItem:
        item = QTreeWidgetItem([display, status, info])
        item.setData(0, Qt.ItemDataRole.UserRole, data)
        return item

    @Slot()
    def refresh_launching_viewers_only(self) -> None:
        if self._lifecycle_state.is_cleaning_up():
            return
        self.render_endpoint_snapshot(self.endpoint_snapshot)

    def _progress_renderer_update_execution_server_item(
        self,
        server_item: QTreeWidgetItem,
        server_info: ExecutionServerInfo,
    ) -> None:
        try:
            executions = {
                execution_id: self._progress_tracker.get_events(execution_id)
                for execution_id in self._progress_tracker.get_execution_ids()
            }
            logger.debug(
                "_update_exec_server: tracker has %d executions, progress events: %s",
                len(executions),
                list(executions.keys()),
            )

            tree_projection = self._progress_tree_builder.build_projection(
                executions=executions,
                running_executions=server_info.running_execution_entries,
                queued_executions=server_info.queued_execution_entries,
                get_subject_name=_execution_subject_name,
            )
            nodes = list(tree_projection.roots)
            summary = summarize_execution_server(tree_projection.runtime)
            logger.debug(
                "SUMMARY: status=%s, info=%s", summary.status_text, summary.info_text
            )
            server_item.setText(1, summary.status_text)
            server_item.setText(2, summary.info_text)
            self._progress_renderer_sync_progress_children(server_item, nodes)
        except Exception:
            logger.exception("Error updating execution server item")

    def _progress_renderer_sync_progress_children(
        self,
        server_item: QTreeWidgetItem,
        nodes: Sequence[RuntimeTreeNode],
    ) -> None:
        """Sync typed nodes while preserving explicit expansion choices."""

        previous_children = tuple(
            server_item.child(index) for index in range(server_item.childCount())
        )
        previous_expansion = self._tree_state_adapter.capture_subtree_expansion_state(
            previous_children
        )

        self._tree_sync_adapter.sync_children(
            server_item,
            self._progress_tree_builder.node_converter.to_tree_nodes(nodes),
        )
        current_children = tuple(
            server_item.child(index) for index in range(server_item.childCount())
        )
        self._tree_state_adapter.restore_subtree_expansion_state(
            current_children,
            previous_expansion,
            default_expanded=True,
        )
        if not previous_children and current_children:
            server_item.setExpanded(True)

    @singledispatchmethod
    def _server_row_presenter_render_server(self, info: BaseServerInfo, status_icon: str) -> QTreeWidgetItem:
        raise NotImplementedError(f"No render for {type(info).__name__}")

    @_server_row_presenter_render_server.register
    def _render_execution_server(self, info: ExecutionServerInfo, status_icon: str) -> QTreeWidgetItem:
        server_text = f"Port {info.port} - Execution Server"
        if not info.ready:
            return self._create_tree_item(server_text, "🚀 Starting", "", info)
        info_text = f"{len(info.workers)} active workers" if info.workers else ""
        return self._create_tree_item(server_text, "✅ Idle", info_text, info)

    @_server_row_presenter_render_server.register
    def _render_viewer_server(self, info: ViewerServerInfo, status_icon: str) -> QTreeWidgetItem:
        kind_name = info.viewer_name.title()
        display_text = f"Port {info.port} - {kind_name} Viewer"
        info_text = ""
        if info.memory_mb is not None:
            info_text = f"Mem: {info.memory_mb:.0f}MB"
            if info.cpu_percent is not None:
                info_text += f" | CPU: {info.cpu_percent:.1f}%"
        return self._create_tree_item(display_text, status_icon, info_text, info)

    @_server_row_presenter_render_server.register
    def _render_generic_server(self, info: GenericServerInfo, status_icon: str) -> QTreeWidgetItem:
        return self._create_tree_item(
            f"Port {info.port} - {info.server_name}", status_icon, "", info
        )

    @singledispatchmethod
    def _server_row_presenter_populate_server_children(
        self, info: BaseServerInfo, server_item: QTreeWidgetItem
    ) -> bool:
        self._log_warning(
            "_populate_server_children: No handler for type %s, using default (no children)",
            type(info).__name__,
        )
        return False

    @_server_row_presenter_populate_server_children.register
    def _populate_execution_server_children(self, info: ExecutionServerInfo, server_item: QTreeWidgetItem) -> bool:
        self._progress_renderer_update_execution_server_item(server_item, info)
        return server_item.childCount() > 0

    @_server_row_presenter_populate_server_children.register
    def _populate_viewer_server_children(self, info: ViewerServerInfo, server_item: QTreeWidgetItem) -> bool:
        return False

    @_server_row_presenter_populate_server_children.register
    def _populate_generic_server_children(self, info: GenericServerInfo, server_item: QTreeWidgetItem) -> bool:
        return False
