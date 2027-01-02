"""Operate an installed ArrayPipeQtApp Studio GUI through MCP outside its source checkout."""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from importlib.metadata import distribution
from pathlib import Path
from typing import TypeVar

from formbridge.bridge.dto import (
    ActionAccepted,
    UiActionInvokeResult,
    UiBridgeCatalog,
    UiBridgeStatus,
    UiWindowCatalog,
    UiWindowSnapshotResult,
)
from formbridge.services.window_snapshot import WindowSnapshotCaptureScope
from PySide6.QtCore import QObject, QTimer, Signal
from zmqruntime import (
    DataControlPortPairAuthority,
    EndpointShutdownMode,
    OperationDeadline,
    resolve_transport_mode,
)
from zmqruntime.shutdown import EndpointShutdownService
from zmqruntime.transport import TransportEndpoint

from arraypipe.agent.capabilities import (
    DesktopLocalCapabilitySurfaceProfile,
    HealthCheckCapability,
)
from arraypipe.agent.capability_declarations import AgentCapability
from arraypipe.agent.dto.mcp import McpServerHealthResult
from arraypipe.agent.dto.runtime_bootstrap_dto import RuntimeServerInfo
from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.agent.services.runtime_server_service import RuntimeServerService
from arraypipe.agent.ui_bridge_capabilities import (
    UiBridgeStatusCapability,
    UiInvokeActionCapability,
    UiListBridgesCapability,
    UiListWindowsCapability,
    UiSnapshotWindowCapability,
)
from arraypipe.application import Application
from arraypipe.authoring.session.operations.datasets import ShowDatasetCode
from arraypipe.authoring.ui_identities import (
    DatasetListWidgetIdentity,
    MainWindowWidgetIdentity,
)
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.mcp.dev_client import McpDevClient, McpDevCommandExecution
from arraypipe.mcp.dev_client_command_base import CapabilityBackedCommandSpec, McpDevCommandSpec
from arraypipe.mcp.dev_client_models import (
    McpDevToolBatchResponse,
    require_mcp_server_import_authority,
)
from arraypipe.mcp.installed_smoke import (
    InstalledSmokePackageIdentity,
    activate_smoke_application,
    assert_not_source_checkout_import,
)
from arraypipe.qt.app import ArrayPipeQtApp
from arraypipe.qt.config import BaseUIConfig, LoggingConfig, QtGuiRuntimeContext
from arraypipe.qt.services.logging_config import configure_gui_logging
from arraypipe.util.process_declaration import resolve_subclass_declaration

AgentDtoT = TypeVar("AgentDtoT")
ResultT = TypeVar("ResultT")
UIConfigBoundT = TypeVar("UIConfigBoundT", bound=BaseUIConfig)


@dataclass(frozen=True, slots=True)
class InstalledGuiSmokeTiming:
    """Safety budget for the complete installed-GUI and MCP acceptance process."""

    operation_timeout_seconds: float = 600.0
    process_exit_grace_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.operation_timeout_seconds <= 0:
            raise ValueError("Installed GUI smoke timeout must be positive.")
        if self.process_exit_grace_seconds <= 0:
            raise ValueError("Installed GUI smoke exit grace must be positive.")

    @property
    def subprocess_timeout_seconds(self) -> float:
        return self.operation_timeout_seconds + self.process_exit_grace_seconds


INSTALLED_GUI_SMOKE_TIMING = InstalledGuiSmokeTiming()


class InstalledGuiSmokePhase(str, Enum):
    """Stable acceptance phases emitted by the installed-GUI Studio probe."""

    VALIDATING_PACKAGE = "validating installed package"
    CONSTRUCTING_APPLICATION = "constructing installed application"
    STARTING_APPLICATION = "starting installed application"
    MAIN_WINDOW_READY = "main window painted and ready"
    WAITING_FOR_FUNCTION_CATALOG = "waiting for endpoint function catalog"
    FUNCTION_CATALOG_READY = "endpoint function catalog ready"
    VALIDATING_EXECUTION_ENDPOINT = "validating execution endpoint"
    STARTING_MCP_SESSION = "starting packaged MCP session"
    MCP_SESSION_READY = "packaged MCP session ready"
    INVOKING_UI_ACTION = "invoking live UI action"
    CAPTURING_WINDOWS = "capturing live windows"
    LIVE_MCP_COMPLETE = "packaged MCP operation complete"
    CLOSING_APPLICATION = "closing installed application"
    APPLICATION_EXITED = "installed application exited"
    STOPPING_EXECUTION_ENDPOINT = "stopping isolated execution endpoint"
    EXECUTION_ENDPOINT_STOPPED = "isolated execution endpoint stopped"
    TIMED_OUT = "acceptance deadline expired"
    FAILED = "acceptance failed"
    COMPLETE = "acceptance complete"


class InstalledGuiSmokeEvidenceJournal:
    """Persist phase evidence while the Studio acceptance process is running."""

    file_name = "installed-gui-phases.jsonl"

    def __init__(self, evidence_directory: Path) -> None:
        evidence_directory.mkdir(parents=True, exist_ok=True)
        self.path = evidence_directory / self.file_name
        self.path.write_text("", encoding="utf-8")
        self._started_at = time.monotonic()
        self._lock = threading.Lock()

    def record(
        self,
        phase: InstalledGuiSmokePhase,
        *,
        detail: str = "",
    ) -> None:
        payload: dict[str, str | float] = {
            "phase": phase.value,
            "elapsed_seconds": round(time.monotonic() - self._started_at, 3),
        }
        if detail:
            payload.update({"detail": detail})
        line = json.dumps(payload, sort_keys=True)
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(f"{line}\n")
            stream.flush()
            os.fsync(stream.fileno())
        message = f"Installed GUI smoke phase: {phase.value}"
        if detail:
            message = f"{message} ({detail})"
        print(message, file=sys.stderr, flush=True)


class InstalledGuiSnapshotEvidenceAuthority:
    """Retain capability-owned native PNG screenshot evidence with SHA-256 verification."""

    @staticmethod
    def _require_content_identity(
        path: Path,
        *,
        sha256: str,
        size_bytes: int,
    ) -> None:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise AssertionError("Installed GUI snapshot SHA-256 does not match its file.")
        if path.stat().st_size != size_bytes:
            raise AssertionError("Installed GUI snapshot size does not match its file.")

    @classmethod
    def retain(
        cls,
        result: UiWindowSnapshotResult,
        *,
        evidence_directory: Path,
    ) -> UiWindowSnapshotResult:
        if not result.captured or result.errors:
            raise AssertionError(f"Installed GUI snapshot failed: {result}")
        resource = result.resource
        if not resource or not resource.path:
            raise AssertionError("Installed GUI snapshot omitted its resource path.")
        if not resource.sha256 or not resource.size_bytes:
            raise AssertionError("Installed GUI snapshot omitted content identity.")
        if resource.mime_type != "image/png":
            raise AssertionError(
                f"Installed GUI snapshot has unexpected MIME type: {resource.mime_type}"
            )
        if not result.width or result.width <= 0:
            raise AssertionError("Installed GUI snapshot omitted a valid width.")
        if not result.height or result.height <= 0:
            raise AssertionError("Installed GUI snapshot omitted a valid height.")

        source_path = Path(resource.path).resolve()
        evidence_root = evidence_directory.resolve()
        if source_path.suffix.lower() != ".png" or not source_path.is_file():
            raise AssertionError(f"Installed GUI snapshot is not a readable PNG: {source_path}")
        cls._require_content_identity(
            source_path,
            sha256=resource.sha256,
            size_bytes=resource.size_bytes,
        )

        evidence_root.mkdir(parents=True, exist_ok=True)
        snapshot_path = evidence_root / source_path.name
        if source_path != snapshot_path:
            shutil.copy2(source_path, snapshot_path)
        cls._require_content_identity(
            snapshot_path,
            sha256=resource.sha256,
            size_bytes=resource.size_bytes,
        )
        return replace(
            result,
            output_dir_path=str(evidence_root),
            resource=replace(
                resource,
                uri=snapshot_path.as_uri(),
                path=str(snapshot_path),
            ),
        )


@dataclass(frozen=True, slots=True)
class InstalledFunctionCatalogSmokeResult:
    """Evidence that the GUI-prewarmed endpoint catalog is usable."""

    resolved_function_id: str
    resolved_import_path: str
    revision: str
    total: int


@dataclass(frozen=True, slots=True)
class InstalledExecutionServerLogEvidence:
    """Readable output observed at the exact log advertised by the endpoint."""

    path: str
    observed_size_bytes: int

    @classmethod
    def from_runtime_server_info(
        cls,
        server_info: RuntimeServerInfo,
    ) -> InstalledExecutionServerLogEvidence:
        log_path = server_info.require_ready_log_file()
        return cls(path=str(log_path), observed_size_bytes=log_path.stat().st_size)


@dataclass(frozen=True, slots=True)
class InstalledLiveMcpSmokeResult:
    """Typed evidence from the packaged MCP operating the live packaged GUI."""

    action_status: str
    bridge_count: int
    bridge_port: int
    bridge_reachable: bool
    bridge_transport: str
    execution_server_log: InstalledExecutionServerLogEvidence
    function_catalog: InstalledFunctionCatalogSmokeResult
    health_status: str
    mcp_server_source_path: str
    mcp_server_version: str
    snapshots: tuple[UiWindowSnapshotResult, ...]
    window_count_after_action: int
    window_count_before_action: int


@dataclass(frozen=True, slots=True)
class InstalledGuiSmokeResult(InstalledSmokePackageIdentity):
    """Validated installed-GUI and packaged-MCP lifecycle evidence."""

    execution_port: int
    execution_transport: str
    exit_code: int
    qt_platform: str
    ready: bool
    startup_error: str
    timed_out: bool
    visible: bool
    live_mcp: InstalledLiveMcpSmokeResult

    def payload(self, *, working_directory: Path) -> dict[str, object]:
        return {
            **asdict(self),
            "working_directory": str(working_directory),
        }


@dataclass(slots=True)
class _StartupObservation:
    """Paint evidence plus one terminal authority for the asynchronous smoke."""

    ready: bool = False
    visible: bool = False
    _completion: Future[InstalledLiveMcpSmokeResult] = field(default_factory=Future)

    def record_ready(self, *, visible: bool) -> None:
        self.ready = True
        self.visible = visible

    def record_failure(self, error: BaseException) -> bool:
        if self._completion.done():
            return False
        self._completion.set_exception(
            AssertionError(
                f"Installed GUI/MCP smoke failed: {type(error).__name__}: {error}"
            )
        )
        return True

    def record_live_mcp(self, result: InstalledLiveMcpSmokeResult) -> bool:
        if self._completion.done():
            return False
        self._completion.set_result(result)
        return True

    def record_timeout(self, *, timeout_seconds: float) -> bool:
        if self._completion.done():
            return False
        self._completion.set_exception(
            TimeoutError(
                f"Installed GUI/MCP smoke did not complete within {timeout_seconds:g} seconds."
            )
        )
        return True

    def result(
        self,
        *,
        application_name: str,
        application_version: str,
        execution_port: int,
        execution_transport: str,
        exit_code: int,
        package_path: Path,
        qt_platform: str,
    ) -> InstalledGuiSmokeResult:
        live_mcp = self._completion.result()
        if not self.ready or not self.visible:
            raise AssertionError(
                f"Installed GUI did not become visibly ready: ready={self.ready}, visible={self.visible}"
            )
        if exit_code != 0:
            raise AssertionError(f"Installed GUI exited with {exit_code}.")
        return InstalledGuiSmokeResult(
            application_name=application_name,
            application_version=application_version,
            package_path=str(package_path),
            execution_port=execution_port,
            execution_transport=execution_transport,
            exit_code=exit_code,
            qt_platform=qt_platform,
            ready=self.ready,
            startup_error="",
            timed_out=False,
            visible=self.visible,
            live_mcp=live_mcp,
        )


def resolve_qt_app_class(qt_app_spec: str) -> type[ArrayPipeQtApp]:
    """Import ``module:ClassName`` and validate that it subclasses ``ArrayPipeQtApp``."""
    return resolve_subclass_declaration(ArrayPipeQtApp, qt_app_spec)


def with_isolated_runtime_topology(
    ui_config: UIConfigBoundT,
    *,
    descriptor_path: Path,
) -> UIConfigBoundT:
    """Allocate isolated execution and UI bridge port pairs through ZMQRuntime."""
    transport_config = ui_config.zmq
    execution_pair = DataControlPortPairAuthority.acquire(
        transport_config,
        transport_mode=transport_config.transport_mode,
        host=transport_config.client_host,
    )
    isolated_transport_config = transport_config.with_default_port(
        execution_pair.data_port
    )

    bridge_config = ui_config.agent_bridge
    bridge_transport_config = isolated_transport_config.with_default_port(
        bridge_config.require_port("Installed GUI bridge smoke")
    )
    bridge_mode = resolve_transport_mode(bridge_config.transport_mode)
    bridge_pair = DataControlPortPairAuthority.acquire(
        bridge_transport_config,
        transport_mode=bridge_mode,
        excluded=(execution_pair.data_port, execution_pair.control_port),
        host=bridge_config.host,
    )
    return replace(
        ui_config,
        zmq=isolated_transport_config,
        agent_bridge=replace(
            bridge_config,
            enabled=True,
            port=bridge_pair.data_port,
            transport_mode=bridge_mode,
            descriptor_file_path=descriptor_path,
        ),
    )


def _typed_tool_payload(
    execution: McpDevCommandExecution,
    *,
    capability: type[AgentCapability],
    payload_type: type[AgentDtoT],
) -> AgentDtoT:
    if execution.returncode != 0:
        diagnostics = execution.rendered_output
        if execution.server_stderr_tail:
            diagnostics += f"\nMCP stderr:\n{execution.server_stderr_tail}"
        raise AssertionError(diagnostics)
    return McpDevToolBatchResponse.for_rendering(execution.payload).require_payload_for(
        capability,
        payload_type,
    )


def accepted_ui_action_status(action_result: UiActionInvokeResult) -> str:
    if action_result.status is not ActionAccepted:
        raise AssertionError(f"Installed UI action was not accepted: {action_result}")
    return action_result.status.name


def _window_ids(catalog: UiWindowCatalog) -> frozenset[str]:
    return frozenset(window.window_id for window in catalog.windows)


def _capture_installed_gui_snapshot(
    client: McpDevClient,
    *,
    descriptor_path: Path,
    evidence_directory: Path,
    timeout_seconds: float,
    window_id: str,
) -> UiWindowSnapshotResult:
    execution = client.execute(
        (
            CapabilityBackedCommandSpec.require_command_for_capability(UiSnapshotWindowCapability),
            window_id,
            "--capture-scope",
            WindowSnapshotCaptureScope.WINDOW.value,
            "--descriptor-file-path",
            str(descriptor_path),
            "--json",
        ),
        timeout_seconds=timeout_seconds,
    )
    result = _typed_tool_payload(
        execution,
        capability=UiSnapshotWindowCapability,
        payload_type=UiWindowSnapshotResult,
    )
    return InstalledGuiSnapshotEvidenceAuthority.retain(
        result,
        evidence_directory=evidence_directory,
    )


def _future_raised_same_error(future: Future[ResultT], error: BaseException) -> bool:
    if future.cancelled() or not future.done():
        return False
    return future.exception() is error


def _result_within(future: Future[ResultT], deadline: OperationDeadline) -> ResultT:
    try:
        return future.result(timeout=deadline.remaining_seconds())
    except TimeoutError as error:
        if _future_raised_same_error(future, error):
            raise
        raise deadline.timeout_error() from error


def verify_installed_function_catalog(
    service: ZMQFunctionCatalogService,
    *,
    execution_services_prepared: Future[None],
    deadline: OperationDeadline,
) -> InstalledFunctionCatalogSmokeResult:
    _result_within(execution_services_prepared, deadline)
    page = _result_within(service.prepare(), deadline)
    if not page.revision.strip():
        raise AssertionError("Installed function catalog omitted its revision.")
    if page.total <= 0 or not page.items:
        raise AssertionError("Installed function catalog is empty.")
    if page.total != len(page.items):
        raise AssertionError(
            f"Installed function catalog read was incomplete: total={page.total} items={len(page.items)}"
        )
    entry = page.items[0]
    resolved = service.resolve(entry.function_id)
    if not callable(resolved):
        raise TypeError(
            f"Installed function catalog returned a non-callable reference: {entry.function_id}"
        )
    return InstalledFunctionCatalogSmokeResult(
        resolved_function_id=entry.function_id,
        resolved_import_path=entry.import_path,
        revision=page.revision,
        total=page.total,
    )


def run_installed_live_mcp_smoke(
    *,
    active_app: type[Application],
    installed_version: str,
    descriptor_path: Path,
    evidence_directory: Path,
    forbidden_root: Path,
    function_catalog_service: ZMQFunctionCatalogService,
    execution_services_prepared: Future[None],
    execution_config: CheckoutZMQConfig,
    deadline: OperationDeadline,
    journal: InstalledGuiSmokeEvidenceJournal,
) -> InstalledLiveMcpSmokeResult:
    journal.record(InstalledGuiSmokePhase.WAITING_FOR_FUNCTION_CATALOG)
    function_catalog = verify_installed_function_catalog(
        function_catalog_service,
        execution_services_prepared=execution_services_prepared,
        deadline=deadline,
    )
    journal.record(
        InstalledGuiSmokePhase.FUNCTION_CATALOG_READY,
        detail=f"{function_catalog.total} functions",
    )
    journal.record(InstalledGuiSmokePhase.VALIDATING_EXECUTION_ENDPOINT)
    runtime_info = RuntimeServerService(config=execution_config).server_info(
        host=execution_config.client_host,
        port=execution_config.default_port,
        transport_mode=execution_config.transport_mode,
        persistent=execution_config.persistent,
        timeout_ms=execution_config.server_info_timeout_ms,
    )
    execution_server_log = InstalledExecutionServerLogEvidence.from_runtime_server_info(
        runtime_info
    )
    windows_command_name = CapabilityBackedCommandSpec.require_command_for_capability(
        UiListWindowsCapability
    )
    invoke_command_name = CapabilityBackedCommandSpec.require_command_for_capability(
        UiInvokeActionCapability
    )
    ui_smoke_command_name = McpDevCommandSpec.for_name("ui-smoke").command

    journal.record(InstalledGuiSmokePhase.STARTING_MCP_SESSION)
    with McpDevClient(
        sys.executable,
        surface_profile=DesktopLocalCapabilitySurfaceProfile(),
        initialize_timeout_seconds=deadline.remaining_seconds(),
    ) as client:
        timeout_text = f"{deadline.remaining_seconds():g}"
        smoke_execution = client.execute(
            (ui_smoke_command_name, "--timeout-seconds", timeout_text),
            timeout_seconds=deadline.remaining_seconds(),
        )
        health = _typed_tool_payload(
            smoke_execution,
            capability=HealthCheckCapability,
            payload_type=McpServerHealthResult,
        )
        bridge_status = _typed_tool_payload(
            smoke_execution,
            capability=UiBridgeStatusCapability,
            payload_type=UiBridgeStatus,
        )
        bridge_catalog = _typed_tool_payload(
            smoke_execution,
            capability=UiListBridgesCapability,
            payload_type=UiBridgeCatalog,
        )
        windows_before = _typed_tool_payload(
            smoke_execution,
            capability=UiListWindowsCapability,
            payload_type=UiWindowCatalog,
        )
        journal.record(InstalledGuiSmokePhase.MCP_SESSION_READY)

        if health.status != "ok" or not health.packaged_resources_ready:
            raise AssertionError(f"Installed MCP health is incomplete: {health}")
        if health.application_version != installed_version:
            raise AssertionError(
                "Installed GUI and MCP versions diverged: "
                f"gui={installed_version} mcp={health.application_version}"
            )
        require_mcp_server_import_authority(health, active_app.import_authority().current())
        server_source_path = Path(health.server_source_path).resolve()
        assert_not_source_checkout_import(
            package_path=server_source_path,
            forbidden_root=forbidden_root.resolve(),
        )
        if not bridge_status.reachable:
            raise AssertionError(f"Installed UI bridge is unreachable: {bridge_status}")
        if Path(bridge_status.descriptor_file_path or "").resolve() != descriptor_path:
            raise AssertionError(
                "Installed MCP selected a different UI bridge descriptor: "
                f"{bridge_status.descriptor_file_path!r}"
            )
        if (
            len(bridge_catalog.bridges) != 1
            or Path(bridge_catalog.bridges[0].descriptor_file_path or "").resolve()
            != descriptor_path
        ):
            raise AssertionError(
                f"Installed MCP did not discover its declared live bridge: {bridge_catalog}"
            )

        required_window_ids = {
            MainWindowWidgetIdentity.require_value(),
            DatasetListWidgetIdentity.require_value(),
        }
        observed_window_ids = _window_ids(windows_before)
        if not required_window_ids <= observed_window_ids:
            raise AssertionError(
                "Installed MCP did not discover required live windows: "
                f"missing={sorted(required_window_ids - observed_window_ids)}"
            )

        journal.record(InstalledGuiSmokePhase.INVOKING_UI_ACTION)
        timeout_text = f"{deadline.remaining_seconds():g}"
        action_execution = client.execute(
            (
                invoke_command_name,
                DatasetListWidgetIdentity.require_value(),
                ShowDatasetCode.operation_id,
                "--request-token",
                "installed-gui-mcp-smoke",
                "--timeout-seconds",
                timeout_text,
            ),
            timeout_seconds=deadline.remaining_seconds(),
        )
        action_result = _typed_tool_payload(
            action_execution,
            capability=UiInvokeActionCapability,
            payload_type=UiActionInvokeResult,
        )
        action_status = accepted_ui_action_status(action_result)

        timeout_text = f"{deadline.remaining_seconds():g}"
        windows_execution = client.execute(
            (windows_command_name, "--timeout-seconds", timeout_text),
            timeout_seconds=deadline.remaining_seconds(),
        )
        windows_after = _typed_tool_payload(
            windows_execution,
            capability=UiListWindowsCapability,
            payload_type=UiWindowCatalog,
        )
        if len(windows_after.windows) <= len(windows_before.windows):
            raise AssertionError(
                "The declared code action did not expose its new live window: "
                f"before={len(windows_before.windows)} after={len(windows_after.windows)}"
            )

        new_window_ids = _window_ids(windows_after) - _window_ids(windows_before)
        if not new_window_ids:
            raise AssertionError("Installed UI action exposed no new window identity.")
        journal.record(InstalledGuiSmokePhase.CAPTURING_WINDOWS)
        evidence_directory.mkdir(parents=True, exist_ok=True)
        snapshots = tuple(
            _capture_installed_gui_snapshot(
                client,
                descriptor_path=descriptor_path,
                evidence_directory=evidence_directory,
                timeout_seconds=deadline.remaining_seconds(),
                window_id=window_id,
            )
            for window_id in (
                MainWindowWidgetIdentity.require_value(),
                *sorted(new_window_ids),
            )
        )

    journal.record(InstalledGuiSmokePhase.LIVE_MCP_COMPLETE)
    return InstalledLiveMcpSmokeResult(
        action_status=action_status,
        bridge_count=len(bridge_catalog.bridges),
        bridge_port=bridge_status.connection.require_port("Installed UI bridge smoke"),
        bridge_reachable=bridge_status.reachable,
        bridge_transport=(
            bridge_status.connection.transport_endpoint(
                execution_config
            ).transport_mode.value
        ),
        execution_server_log=execution_server_log,
        function_catalog=function_catalog,
        health_status=health.status,
        mcp_server_source_path=str(server_source_path),
        mcp_server_version=health.application_version,
        snapshots=snapshots,
        window_count_after_action=len(windows_after.windows),
        window_count_before_action=len(windows_before.windows),
    )


def shutdown_isolated_execution_endpoint(ui_config: BaseUIConfig) -> None:
    """Stop only the execution endpoint allocated for this smoke process."""
    transport_config = ui_config.zmq
    endpoint = TransportEndpoint(
        host=transport_config.client_host,
        port=transport_config.default_port,
        transport_mode=resolve_transport_mode(transport_config.transport_mode),
    )
    outcome = EndpointShutdownService.for_endpoint(
        transport_config,
        endpoint,
    ).shutdown_ports(
        ports=[endpoint.port],
        mode=EndpointShutdownMode.FORCE,
    )
    if not outcome.succeeded or endpoint.port not in outcome.terminated_ports:
        raise AssertionError(outcome.failure_message)


def run_installed_gui_smoke(
    *,
    qt_app_spec: str,
    evidence_directory: Path,
    forbidden_root: Path,
    timeout_seconds: float,
    app_spec: str = "",
    app_argv: Sequence[str] = (),
) -> InstalledGuiSmokeResult:
    """Exercise installed Studio GUI readiness, packaged MCP control, and shutdown."""
    if timeout_seconds <= 0:
        raise ValueError("GUI startup smoke timeout must be positive.")

    journal = InstalledGuiSmokeEvidenceJournal(evidence_directory)
    journal.record(InstalledGuiSmokePhase.VALIDATING_PACKAGE)

    active_app = activate_smoke_application(app_spec)
    qt_app_cls = resolve_qt_app_class(qt_app_spec)
    os.environ.update({active_app.environment_variable("CPU_ONLY"): "true"})

    authority = active_app.import_authority().current()
    pkg_mod = importlib.import_module(authority.package_name)
    pkg_file = pkg_mod.__file__ or ""
    if not pkg_file:
        raise AssertionError(f"Package {authority.package_name!r} has no __file__.")
    package_path = Path(pkg_file).resolve()
    assert_not_source_checkout_import(
        package_path=package_path,
        forbidden_root=forbidden_root.resolve(),
    )

    dist_name = active_app.distribution.distribution_name()
    installed_version = distribution(dist_name).version

    journal.record(InstalledGuiSmokePhase.CONSTRUCTING_APPLICATION)
    descriptor_path = (Path.cwd() / "ui_bridge.json").resolve()
    ui_config_cls = qt_app_cls.ui_config_type
    ui_config = with_isolated_runtime_topology(
        ui_config_cls(
            check_for_updates_on_startup=False,
            logging=LoggingConfig(enable_console_logging=False),
        ),
        descriptor_path=descriptor_path,
    )
    os.environ.update(
        {active_app.ui_bridge_descriptor_file_variable(): str(descriptor_path)}
    )
    runtime_context = QtGuiRuntimeContext(
        ui_config=ui_config,
        pipeline_runtime=GlobalPipelineConfig(),
    )
    configure_gui_logging(ui_config.logging)
    effective_argv = [f"{active_app.name}-gui-installed-smoke", *app_argv]
    application = qt_app_cls(
        effective_argv,
        runtime_context=runtime_context,
    )
    journal.record(InstalledGuiSmokePhase.STARTING_APPLICATION)
    deadline = OperationDeadline.after_milliseconds(
        round(timeout_seconds * 1_000),
        operation="installed GUI and packaged MCP smoke",
    )
    observation = _StartupObservation()
    worker_threads: list[threading.Thread] = []

    class McpSmokeCompletion(QObject):
        succeeded = Signal(object)
        failed = Signal(object)

    completion = McpSmokeCompletion()

    def close_application() -> None:
        journal.record(InstalledGuiSmokePhase.CLOSING_APPLICATION)
        main_window = application.main_window
        if not main_window:
            application.exit(1)
            return
        main_window.close()

    def startup_ready() -> None:
        main_window = application.main_window
        observation.record_ready(
            visible=bool(main_window and main_window.isVisible())
        )
        journal.record(InstalledGuiSmokePhase.MAIN_WINDOW_READY)
        if not main_window:
            startup_failed(RuntimeError("Main window is missing on startup_ready."))
            return

        def run_live_mcp() -> None:
            try:
                live_result = run_installed_live_mcp_smoke(
                    active_app=active_app,
                    installed_version=installed_version,
                    descriptor_path=descriptor_path,
                    evidence_directory=evidence_directory,
                    forbidden_root=forbidden_root,
                    function_catalog_service=application.function_catalog_service,
                    execution_services_prepared=(
                        main_window.service_adapter.execute_async_operation(
                            main_window._prepare_execution_services
                        )
                    ),
                    execution_config=ui_config.zmq,
                    deadline=deadline,
                    journal=journal,
                )
            except (AssertionError, LookupError, OSError, RuntimeError, TimeoutError, TypeError, ValueError) as error:
                completion.failed.emit(error)
                return
            completion.succeeded.emit(live_result)

        thread = threading.Thread(
            target=run_live_mcp,
            name="installed-live-mcp-smoke",
        )
        worker_threads.append(thread)
        thread.start()

    def startup_failed(error: BaseException) -> None:
        if observation.record_failure(error):
            journal.record(
                InstalledGuiSmokePhase.FAILED,
                detail=f"{type(error).__name__}: {error}",
            )
            close_application()

    def live_mcp_succeeded(live_result: InstalledLiveMcpSmokeResult) -> None:
        if observation.record_live_mcp(live_result):
            close_application()

    def startup_timed_out() -> None:
        if observation.record_timeout(timeout_seconds=timeout_seconds):
            journal.record(InstalledGuiSmokePhase.TIMED_OUT)
            close_application()

    completion.succeeded.connect(live_mcp_succeeded)
    completion.failed.connect(startup_failed)
    QTimer.singleShot(deadline.timeout_ms, startup_timed_out)
    try:
        exit_code = application.run(
            on_main_window_ready=startup_ready,
            on_startup_failure=startup_failed,
        )
        journal.record(InstalledGuiSmokePhase.APPLICATION_EXITED)
    finally:
        for thread in worker_threads:
            thread.join(timeout=deadline.remaining_seconds_or_zero())
            if thread.is_alive() and observation.record_timeout(
                timeout_seconds=timeout_seconds
            ):
                journal.record(InstalledGuiSmokePhase.TIMED_OUT)
        journal.record(InstalledGuiSmokePhase.STOPPING_EXECUTION_ENDPOINT)
        shutdown_isolated_execution_endpoint(ui_config)
        journal.record(InstalledGuiSmokePhase.EXECUTION_ENDPOINT_STOPPED)
    if descriptor_path.exists():
        raise AssertionError(
            f"Installed UI bridge descriptor survived shutdown: {descriptor_path}"
        )
    result = observation.result(
        application_name=active_app.name,
        application_version=installed_version,
        execution_port=ui_config.zmq.default_port,
        execution_transport=ui_config.zmq.transport_mode.value,
        exit_code=exit_code,
        package_path=package_path,
        qt_platform=application.platformName(),
    )
    journal.record(InstalledGuiSmokePhase.COMPLETE)
    return result


def build_parser(
    *,
    default_app_spec: str = "",
    default_qt_app_spec: str = "arraypipe.qt.app:ArrayPipeQtApp",
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--application",
        default=default_app_spec,
        help="Optional Application module or 'module:Class' activated before GUI setup.",
    )
    parser.add_argument(
        "--qt-app",
        required=not bool(default_qt_app_spec),
        default=default_qt_app_spec,
        help="ArrayPipeQtApp subclass specification ('package.module:QtAppClass').",
    )
    parser.add_argument(
        "--forbid-import-root",
        type=Path,
        required=True,
        help="Source checkout root that must not own the imported package.",
    )
    parser.add_argument(
        "--evidence-directory",
        type=Path,
        required=True,
        help="Directory receiving validated PNG screenshots and phase JSONL evidence.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=INSTALLED_GUI_SMOKE_TIMING.operation_timeout_seconds,
        help="Maximum time for painted GUI readiness and live MCP operation.",
    )
    parser.add_argument(
        "--app-arg",
        dest="app_args",
        action="append",
        default=None,
        help="Optional extra CLI argument forwarded to the Qt application constructor.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    default_app_spec: str = "",
    default_qt_app_spec: str = "arraypipe.qt.app:ArrayPipeQtApp",
    default_app_argv: Sequence[str] = (),
) -> int:
    faulthandler.enable()
    args = build_parser(
        default_app_spec=default_app_spec,
        default_qt_app_spec=default_qt_app_spec,
    ).parse_args(argv)
    effective_app_argv = (
        tuple(default_app_argv) if args.app_args is None else tuple(args.app_args)
    )
    original_cwd = Path.cwd()
    evidence_dir = args.evidence_directory.resolve()
    with tempfile.TemporaryDirectory(prefix="arraypipe-installed-gui-") as tmp_dir:
        work_dir = Path(tmp_dir).resolve()
        os.chdir(work_dir)
        try:
            result = run_installed_gui_smoke(
                qt_app_spec=args.qt_app,
                evidence_directory=evidence_dir,
                forbidden_root=args.forbid_import_root,
                timeout_seconds=args.timeout_seconds,
                app_spec=args.application,
                app_argv=effective_app_argv,
            )
            payload = result.payload(working_directory=work_dir)
        finally:
            os.chdir(original_cwd)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
