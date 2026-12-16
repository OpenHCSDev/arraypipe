"""Selected-dataset workflow dispatch and event-driven wait command."""

from __future__ import annotations

import argparse
import asyncio
from typing import cast

from arraypipe.mcp.dev_client_command_base import CapabilityBackedCommandSpec

from formbridge.bridge.service import (
    DEFAULT_UI_BRIDGE_TIMEOUT_MS,
    UiBridgeGatewayTimeoutError,
)
from formbridge.selection import SelectedItems, SelectionScope
from python_introspect import JsonValue

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.ui_bridge_capabilities import UiSelectedDatasetWorkflowCapability
from arraypipe.agent.dto.session import (
    DatasetRowState,
    SessionEventBatch,
    SessionEventsRequest,
)
from arraypipe.agent.dto.ui_bridge import (
    UiSelectedDatasetWorkflowKind,
    UiSelectedDatasetWorkflowRequest,
)
from arraypipe.authoring.ui_identities import DatasetListStateSurfaceIdentity
from arraypipe.mcp.dev_client_call_models import McpDevToolCall
from arraypipe.mcp.dev_client_cli_models import add_ui_connection_options
from arraypipe.mcp.dev_client_cli_options import (
    state_surface_tool_arguments,
    ui_request_tool_arguments,
    workflow_operation_receipt_tool_arguments,
)
from arraypipe.mcp.dev_client_models import (
    McpDevToolBatchResponse,
    McpDevToolResult,
)
from arraypipe.mcp.dev_client_rendering import McpDevOutputRenderer
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.dev_client_socket_sessions import call_mcp_tool
from arraypipe.mcp.dev_client_wire_models import MCP_TOOL_TIMEOUT_MARGIN_SECONDS
from formbridge.bridge.dto import (
    UiBridgeOperationRef,
    UiBridgeOperationStatus,
)
from arraypipe.agent.dto.ui_bridge import UiSelectedDatasetWorkflowResult
from arraypipe.execution.manager_execution_state import ManagerExecutionState
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar
from formbridge.bridge.dto import UiStateSurfaceDocument
from python_introspect import dataclass_from_mapping
from arraypipe.agent.dto.ui_bridge import (
    UiDatasetListState,
)
from arraypipe.authoring.session.operations import SessionOperation
from arraypipe.authoring.session.operations.datasets import DatasetWorkflowOperation
from arraypipe.registry import KeyedAutoRegistry
from arraypipe.util.jsonable import Jsonable
from arraypipe.agent.dto.session import PipelineStepState
from arraypipe.agent.dto.ui_bridge import (
    UiDebugActionState,
    UiDebugRuntimeFrameState,
    UiPipelineDebugSessionState,
    UiPipelineEditorState,
)
from arraypipe.authoring.ui_identities import (
    PipelineDebugSessionStateSurfaceIdentityDeclaration,
    PipelineEditorStateSurfaceIdentityDeclaration,
)
from arraypipe.mcp.dev_client_render_options import (
    CatalogRenderOptions,
    McpDevOutputRenderOptions,
)
from formbridge.bridge.dto import (
    UiLiveOverviewSection,
    UiLiveOverviewState,
    UiStateSurfaceCatalog,
    UiStateSurfaceEnvelope,
    UiStateSurfaceSummary,
)
from formbridge.bridge.identities import (
    UiLiveOverviewStateSurfaceIdentityDeclaration,
    UiStateSurfaceIdentityDeclarationBase,
)


class UiStateSurfaceCatalogRenderer(McpDevOutputRenderer[CatalogRenderOptions]):
    """Compact renderer for UI state-surface catalogs."""

    output_contract = UiStateSurfaceCatalog
    render_options_type = CatalogRenderOptions

    @classmethod
    def render_payload(
        cls, payload: UiStateSurfaceCatalog, options: CatalogRenderOptions
    ) -> str:
        surfaces, visible = options.select(payload.surfaces, cls._surface_line)
        lines = [
            f"State surfaces: count={len(payload.surfaces)} matched={len(surfaces)} "
            f"shown={len(visible)}",
            *options.filter_lines(),
        ]
        if visible:
            lines.append("Surfaces:")
            lines.extend(cls._surface_line(surface) for surface in visible)
        if len(visible) < len(surfaces):
            lines.append(f"...<truncated {len(surfaces) - len(visible)} surfaces>")
        return "\n".join(lines)

    @classmethod
    def _surface_line(cls, surface: UiStateSurfaceSummary) -> str:
        return (
            f"- {surface.surface_id}: widget={surface.widget_id} "
            f"readable={surface.readable} "
            f"selection={surface.current_selection_count}/{surface.total_scope_count} "
            f"modes={cls.sequence_text(surface.supported_selection_modes)} "
            f"title={cls.quoted(surface.title)}"
        )


class UiStateSurfaceStateRenderer(McpDevOutputRenderer):
    """Presentation of one state surface's declared state record.

    A member declares the surface identity it presents and, as its
    ``output_contract``, the state DTO that surface's document carries.
    """

    surface_identity: ClassVar[type[UiStateSurfaceIdentityDeclarationBase]]

    @classmethod
    def for_surface_id(cls, surface_id: str) -> type[UiStateSurfaceStateRenderer] | None:
        return next(
            (
                renderer
                for renderer in McpDevOutputRenderer.__registry__.values()
                if issubclass(renderer, cls)
                and renderer.surface_identity.value == surface_id
            ),
            None,
        )

    @classmethod
    def state_from_document(cls, document: UiStateSurfaceDocument):
        contract = cls.output_contract
        if contract is None:
            raise TypeError(f"{cls.__name__} declares no output_contract.")
        return dataclass_from_mapping(contract, document.payload)

    @classmethod
    def revision_lines(cls, state: UiStateSurfaceEnvelope) -> tuple[str, ...]:
        lines = [f"Revision: {cls.text(state.current_revision_token)}"]
        lines.extend(
            cls.optional_lines(
                state.current_snapshot,
                lambda snapshot: (
                    f"Snapshot: {snapshot.index} {cls.quoted(snapshot.label)}",
                ),
            )
        )
        return tuple(lines)


class DatasetListStateSurfaceRenderer(UiStateSurfaceStateRenderer):
    """Compact renderer for dataset-list state-surface rows."""

    surface_identity = DatasetListStateSurfaceIdentity
    output_contract = UiDatasetListState

    @classmethod
    def render_payload(
        cls, payload: UiDatasetListState, options: McpDevOutputRenderOptions
    ) -> str:
        lines = [
            f"Datasets: rows={len(payload.rows)} "
            f"selected={payload.summary.current_selection_count} "
            f"manager={payload.manager_execution_state}",
            *cls.revision_lines(payload),
        ]
        if payload.rows:
            lines.append("Rows:")
            lines.extend(cls.row_lines(payload.rows))
        return "\n".join(lines)

    @classmethod
    def row_lines(cls, rows: tuple[DatasetRowState, ...]) -> list[str]:
        """The one presentation of a dataset-list row, shared by workflow waits."""
        lines: list[str] = []
        for row in rows:
            parts = [
                f"state={cls.text(row.orchestrator_state)}",
                f"status={cls.text(row.status_prefix or None)}",
                f"init={row.initialized}",
                f"compiled={row.compiled}",
                f"active={row.execution_active}",
                f"terminal={cls.text(row.terminal_status)}",
                f"selected={row.selected}",
            ]
            for label, value in (
                ("root", row.root),
                ("output", row.output_root),
                ("source", row.source_root),
            ):
                parts.extend(cls.optional_lines(value, lambda text, lbl=label: (f"{lbl}={text}",)))
            lines.append(f"- {row.name}: " + ", ".join(parts))
        return lines


class PipelineEditorStateSurfaceRenderer(UiStateSurfaceStateRenderer):
    """Compact renderer for PipelineEditor state-surface step rows."""

    surface_identity = PipelineEditorStateSurfaceIdentityDeclaration
    output_contract = UiPipelineEditorState

    @classmethod
    def render_payload(
        cls, payload: UiPipelineEditorState, options: McpDevOutputRenderOptions
    ) -> str:
        summary = payload.summary
        lines = [
            f"Pipeline editor: steps={len(payload.steps)} "
            f"selected={summary.current_selection_count}/{summary.total_scope_count} "
            f"dataset={cls.text(payload.current_dataset_scope_id)} "
            f"pipeline={cls.text(payload.pipeline_scope_id)}",
            *cls.revision_lines(payload),
        ]
        if payload.selected_scope_ids:
            lines.append(
                f"Selected scopes: {cls.sequence_text(payload.selected_scope_ids)}"
            )
        if payload.steps:
            lines.append("Steps:")
            lines.extend(cls._step_line(step) for step in payload.steps)
        return "\n".join(lines)

    @classmethod
    def _step_line(cls, step: PipelineStepState) -> str:
        parts = [
            f"enabled={step.enabled}",
            f"selected={step.selected}",
            f"funcs={cls.sequence_text(step.function_names)}",
        ]
        if step.function_ids:
            parts.append(f"ids={','.join(step.function_ids)}")
        if step.debug_pause:
            parts.append("debug_pause=True")
        parts.extend(
            cls.optional_lines(step.step_scope_id, lambda scope: (f"scope={scope}",))
        )
        markers = ("*" if step.dirty else "") + ("_" if step.default_diff else "")
        marker_text = f"[{markers}] " if markers else ""
        return f"- {step.index}. {marker_text}{step.name}: " + ", ".join(parts)


class PipelineDebugSessionStateSurfaceRenderer(UiStateSurfaceStateRenderer):
    """Compact renderer for PipelineEditor debug-session state."""

    surface_identity = PipelineDebugSessionStateSurfaceIdentityDeclaration
    output_contract = UiPipelineDebugSessionState

    @classmethod
    def render_payload(
        cls, payload: UiPipelineDebugSessionState, options: McpDevOutputRenderOptions
    ) -> str:
        text = cls.text
        lines = [
            f"Pipeline debug: phase={payload.phase} "
            f"dataset={text(payload.current_dataset_scope_id)} "
            f"pipeline={text(payload.pipeline_scope_id)} "
            f"manager={payload.manager_execution_state}",
            f"Target: initialized={payload.initialized} compiled={payload.compiled} "
            f"terminal={text(payload.terminal_status)}",
            f"Session: id={text(payload.active_session_id)} "
            f"execution={text(payload.execution_id)} axis={text(payload.axis_id)} "
            f"source_group={text(payload.selected_source_group)}",
            f"Revision: {text(payload.current_revision_token)}",
        ]
        lines.extend(
            cls.optional_lines(
                payload.cursor,
                lambda cursor: (
                    f"Cursor: step={cursor.step_index} "
                    f"scope={text(cursor.step_scope_id)} group={text(cursor.group_key)} "
                    f"invocation={text(cursor.invocation_key)} dirty={cursor.dirty}",
                ),
            )
        )
        lines.extend(
            cls.optional_lines(
                payload.current_frame,
                lambda frame: (cls._frame_line("Current frame", frame),),
            )
        )
        if payload.last_frame != payload.current_frame:
            lines.extend(
                cls.optional_lines(
                    payload.last_frame,
                    lambda frame: (cls._frame_line("Last frame", frame),),
                )
            )
        if payload.actions:
            lines.append("Actions:")
            lines.extend(cls._action_line(action) for action in payload.actions)
        return "\n".join(lines)

    @classmethod
    def _frame_line(cls, label: str, frame: UiDebugRuntimeFrameState) -> str:
        return (
            f"{label}: event={frame.event_type} step={frame.step_name} "
            f"callable={cls.text(frame.callable_name)} "
            f"axis={frame.progress_identity.axis_id} "
            f"snapshot={cls.text(frame.snapshot_id)} "
            f"invocation={cls.text(frame.cursor.invocation_key)}"
        )

    @classmethod
    def _action_line(cls, action: UiDebugActionState) -> str:
        disabled = (
            action.for_action_action_line()
        )
        return (
            f"- {action.action_id}: enabled={action.enabled} "
            f"placement={action.placement} title={cls.quoted(action.label)}{disabled}"
        )


class UiStateSurfaceRenderer(McpDevOutputRenderer):
    """State-surface documents, presented by the surface's state renderer."""

    output_contract = UiStateSurfaceDocument

    @classmethod
    def render_payload(
        cls, payload: UiStateSurfaceDocument, options: McpDevOutputRenderOptions
    ) -> str:
        summary = payload.summary
        state_renderer = UiStateSurfaceStateRenderer.for_surface_id(summary.surface_id)
        if state_renderer is not None:
            return state_renderer.render_payload(
                state_renderer.state_from_document(payload), options
            )
        lines = [
            f"Surface: {summary.surface_id}",
            f"Title: {summary.title}",
            f"Readable: {summary.readable}",
            f"Selection: {cls.text(payload.selection_mode)}",
            f"Revision: {cls.text(payload.current_revision_token)}",
        ]
        if not summary.readable:
            lines.append("Next: state-surfaces")
        return "\n".join(lines)


class UiLiveOverviewStateSurfaceRenderer(UiStateSurfaceStateRenderer):
    """Compact renderer for the live UI overview surface."""

    surface_identity = UiLiveOverviewStateSurfaceIdentityDeclaration
    output_contract = UiLiveOverviewState

    @classmethod
    def render_payload(
        cls, payload: UiLiveOverviewState, options: McpDevOutputRenderOptions
    ) -> str:
        lines = [
            f"UI live overview: sections={len(payload.sections)}",
            f"Revision: {cls.text(payload.current_revision_token)}",
        ]
        for section in payload.sections:
            lines.extend(cls._section_lines(section))
        return "\n".join(lines)

    @classmethod
    def _section_lines(cls, section: UiLiveOverviewSection) -> list[str]:
        metric_text = " ".join(
            f"{metric.label}={metric.value}" for metric in section.metrics
        )
        lines = [f"{section.title}: {section.summary} {metric_text}".rstrip()]
        for item in section.items:
            parts = [f"severity={item.severity}"]
            for label, value in (
                ("status", item.status),
                ("detail", item.detail),
                ("surface", item.source_surface_id),
                ("window", item.source_window_id),
            ):
                parts.extend(cls.optional_lines(value, lambda text: (f"{label}={text}",)))
            lines.append(f"- {item.label}: " + " ".join(parts))
        return lines



DEFAULT_WORKFLOW_POLL_INTERVAL_SECONDS = 0.5


DEFAULT_WORKFLOW_POLL_TIMEOUT_SECONDS = 30.0


class WorkflowPollSummaryStatus(KeyedAutoRegistry, registry_key="name"):
    """Machine-readable selected-workflow polling outcome; ``name`` is its spelling."""

    name: ClassVar[str | None]

    handle_mcp_error: ClassVar[bool] = True

    handle_poll_workflow_state: ClassVar[bool] = False


class PollCompleted(WorkflowPollSummaryStatus):
    name = "completed"

    handle_mcp_error = False

    handle_poll_workflow_state = True


class PollFailed(WorkflowPollSummaryStatus):
    name = "failed"


class PollTimedOut(WorkflowPollSummaryStatus):
    name = "timeout"


class PollSkipped(WorkflowPollSummaryStatus):
    name = "skipped"


class WorkflowPollSkipReason(str, Enum):
    """Machine-readable reason selected-workflow polling did not start."""

    poll_status: type[WorkflowPollSummaryStatus]

    WORKFLOW_NOT_ACCEPTED = (
        "workflow_not_accepted",
        PollSkipped,
    )
    WORKFLOW_TOOL_ERROR = (
        "workflow_tool_error",
        PollSkipped,
    )
    OPERATION_RECEIPT_MISSING = (
        "operation_receipt_missing",
        PollFailed,
    )
    OPERATION_RECEIPT_FAILED = (
        "operation_receipt_failed",
        PollFailed,
    )
    OPERATION_RECEIPT_TIMEOUT = (
        "operation_receipt_timeout",
        PollTimedOut,
    )

    def __new__(
        cls,
        value: str,
        poll_status: type[WorkflowPollSummaryStatus],
    ) -> WorkflowPollSkipReason:
        member = str.__new__(cls, value)
        member._value_ = value
        member.poll_status = poll_status
        return member


@dataclass(frozen=True, slots=True)
class WorkflowStatePollPolicy:
    """Terminal-state policy for one selected dataset workflow step."""

    operation: type[DatasetWorkflowOperation]

    @classmethod
    def from_workflow_text(cls, workflow: str) -> WorkflowStatePollPolicy:
        operation = SessionOperation.named(UiSelectedDatasetWorkflowKind(workflow).value)
        if not issubclass(operation, DatasetWorkflowOperation):
            raise TypeError(f"{workflow!r} is not a dataset workflow step.")
        return cls(operation=operation)

    def can_evaluate(
        self,
        result: McpDevToolResult,
        baseline: WorkflowPollBaseline,
    ) -> bool:
        """Return whether this observation can prove workflow terminality."""
        return baseline.changed_by(result) or self.operation.terminal_state_is_idempotent


@dataclass(frozen=True, slots=True)
class WorkflowPollSummary(Jsonable):
    """Structured selected-workflow polling summary for agent recovery logic."""

    tool_name: ClassVar[str] = "mcp_dev_selected_workflow_poll"
    workflow: str | None
    status: type[WorkflowPollSummaryStatus]
    poll_requested: bool
    poll_completed: bool
    poll_count: int
    target_scope_ids: tuple[str, ...]
    skip_reason: WorkflowPollSkipReason | None
    action_status: str | None
    transient_poll_error_count: int = 0

    @property
    def mcp_error(self) -> bool:
        return self.status.handle_mcp_error

    def append_skip_reason_line(self, lines: list[str]) -> None:
        """Append the formatted skip-reason line when this summary recorded one."""
        if self.skip_reason is not None:
            lines.append(f"Skip reason: {self.skip_reason.value}")

    def as_payload(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "poll_status": self.status.name,
            "poll_requested": self.poll_requested,
            "poll_completed": self.poll_completed,
            "poll_count": self.poll_count,
            "target_scope_ids": list(self.target_scope_ids),
        }
        if self.workflow is not None:
            payload["workflow"] = self.workflow
        if self.skip_reason is not None:
            payload["skip_reason"] = self.skip_reason.value
        if self.action_status is not None:
            payload["action_status"] = self.action_status
        if self.transient_poll_error_count:
            payload["transient_poll_error_count"] = self.transient_poll_error_count
        return payload

    def to_jsonable(self) -> JsonValue:
        """The owning summary preserves its existing external CLI projection."""
        return self.as_payload()


@dataclass(frozen=True, slots=True)
class WorkflowPollBaseline:
    """State-surface identity captured before dispatching a UI workflow."""

    revision_token: str | None
    object_state_token: int | None

    @classmethod
    def from_result(
        cls,
        result: McpDevToolResult,
    ) -> WorkflowPollBaseline | None:
        state = dataset_manager_state(result)
        if state is None:
            return None
        return cls(
            revision_token=state.current_revision_token,
            object_state_token=state.object_state_token,
        )

    def changed_by(self, result: McpDevToolResult) -> bool:
        state = dataset_manager_state(result)
        if state is None:
            return False
        return state.for_state_changed_by(self)


def state_surface_document(result: McpDevToolResult) -> UiStateSurfaceDocument | None:
    """Retain the declared envelope; only its dynamic document body is JSON."""
    return result.decoded_payload_as(UiStateSurfaceDocument)


def dataset_manager_state(result: McpDevToolResult) -> UiDatasetListState | None:
    """The dataset-manager state carried by a state-surface read, decoded once."""
    document = state_surface_document(result)
    if document is None or not document.payload:
        return None
    return dataclass_from_mapping(UiDatasetListState, document.payload)



def workflow_result_was_accepted(result: McpDevToolResult) -> bool:
    payload = workflow_result_payload(result)
    return payload is not None and payload.action_result.status.accepted


def workflow_result_action_status(result: McpDevToolResult) -> str | None:
    payload = workflow_result_payload(result)
    return None if payload is None else payload.action_result.status.name


def workflow_result_event_sequence(result: McpDevToolResult) -> int:
    """The session event sequence the accepted workflow started at."""
    return workflow_result_payload(result).action_result.event_sequence


def workflow_result_operation_id(result: McpDevToolResult) -> str | None:
    payload = workflow_result_payload(result)
    if payload is None:
        return None
    return payload.action_result.receipt.bridge_operation_id


def workflow_result_payload(
    result: McpDevToolResult,
) -> UiSelectedDatasetWorkflowResult | None:
    """Consume the same nominal result already decoded at wire ingress."""
    return result.decoded_payload_as(UiSelectedDatasetWorkflowResult)


def workflow_poll_skip_reason(result: McpDevToolResult) -> WorkflowPollSkipReason:
    if result.mcp_error:
        return WorkflowPollSkipReason.WORKFLOW_TOOL_ERROR
    return WorkflowPollSkipReason.WORKFLOW_NOT_ACCEPTED


def workflow_result_target_scope_ids(result: McpDevToolResult) -> tuple[str, ...]:
    payload = workflow_result_payload(result)
    return () if payload is None else payload.action_result.target_scope_ids


def ui_bridge_operation_result(
    result: McpDevToolResult,
) -> UiBridgeOperationRef | None:
    """Consume the bridge-operation contract already decoded at ingress."""
    return result.decoded_payload_as(UiBridgeOperationRef)


def workflow_operation_receipt_skip_reason(
    result: McpDevToolResult,
) -> WorkflowPollSkipReason | None:
    """Return why a bridge receipt prevents domain-state polling, if any."""
    operation = ui_bridge_operation_result(result)
    if operation is None or operation.errors:
        return WorkflowPollSkipReason.OPERATION_RECEIPT_FAILED
    try:
        status = UiBridgeOperationStatus.named(operation.status)
    except ValueError:
        return WorkflowPollSkipReason.OPERATION_RECEIPT_FAILED
    return status.select_completion(
        active=WorkflowPollSkipReason.OPERATION_RECEIPT_TIMEOUT,
        succeeded=None,
        failed=WorkflowPollSkipReason.OPERATION_RECEIPT_FAILED,
    )


def workflow_poll_has_reached_terminal_state(
    result: McpDevToolResult,
    *,
    target_scope_ids: tuple[str, ...],
    policy: WorkflowStatePollPolicy,
) -> bool:
    if not workflow_poll_manager_is_idle(result):
        return False
    rows = workflow_poll_target_rows(
        result,
        target_scope_ids=target_scope_ids,
    )
    if not rows:
        return False

    return all(policy.operation.terminal_for_row(row) for row in rows)


def workflow_poll_terminal_status(
    result: McpDevToolResult,
    *,
    target_scope_ids: tuple[str, ...],
    policy: WorkflowStatePollPolicy,
) -> type[WorkflowPollSummaryStatus] | None:
    if not workflow_poll_manager_is_idle(result):
        return None
    rows = workflow_poll_target_rows(
        result,
        target_scope_ids=target_scope_ids,
    )
    if not rows:
        return None
    if any(policy.operation.failed_for_row(row) for row in rows):
        return PollFailed
    if all(policy.operation.terminal_for_row(row) for row in rows):
        return PollCompleted
    return None


def workflow_poll_manager_is_idle(result: McpDevToolResult) -> bool:
    """Return whether the workflow owner has completed batch finalization."""
    state = dataset_manager_state(result)
    if state is None:
        return False
    try:
        return not ManagerExecutionState(state.manager_execution_state).busy
    except ValueError:
        return False


def workflow_poll_target_rows(
    result: McpDevToolResult,
    *,
    target_scope_ids: tuple[str, ...],
) -> tuple[DatasetRowState, ...]:
    state = dataset_manager_state(result)
    if state is None:
        return ()
    if not target_scope_ids:
        return state.rows
    return tuple(row for row in state.rows if row.scope_id in target_scope_ids)


def workflow_poll_summary_result(
    *,
    workflow: str | None = None,
    status: type[WorkflowPollSummaryStatus] | None = None,
    poll_requested: bool,
    poll_completed: bool,
    poll_count: int,
    target_scope_ids: tuple[str, ...] = (),
    skip_reason: WorkflowPollSkipReason | None = None,
    action_status: str | None = None,
    transient_poll_error_count: int = 0,
) -> McpDevToolResult:
    if status is None:
        status = PollCompleted if poll_completed else PollTimedOut
    summary = WorkflowPollSummary(
        workflow=workflow,
        status=status,
        poll_requested=poll_requested,
        poll_completed=poll_completed,
        poll_count=poll_count,
        target_scope_ids=target_scope_ids,
        skip_reason=skip_reason,
        action_status=action_status,
        transient_poll_error_count=transient_poll_error_count,
    )
    return McpDevToolResult(
        tool=WorkflowPollSummary.tool_name,
        mcp_error=summary.mcp_error,
        payloads=(summary,),
    )



def selected_workflow_tool_arguments(
    args: argparse.Namespace,
) -> dict[str, JsonValue]:
    request = UiSelectedDatasetWorkflowRequest.from_fields(
        workflow=UiSelectedDatasetWorkflowKind(args.workflow),
        require_confirmation=args.require_confirmation,
    )
    return ui_request_tool_arguments(
        args,
        request,
        timeout_ms=args.timeout_ms,
    )


class SelectedWorkflowCommandSpec(CapabilityBackedCommandSpec):
    capability = UiSelectedDatasetWorkflowCapability

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        state_surface_id = DatasetListStateSurfaceIdentity.require_value()
        parser.add_argument(
            "workflow",
            choices=tuple(workflow.value for workflow in UiSelectedDatasetWorkflowKind),
        )
        parser.add_argument(
            "--require-confirmation",
            action="store_true",
            help="Ask the UI bridge to reject the workflow unless confirmation is disabled.",
        )
        parser.add_argument(
            "--wait",
            "--poll-state",
            dest="poll_state",
            action="store_true",
            help=(
                f"After accepted dispatch, wait on {state_surface_id} until the "
                "selected workflow reaches its terminal state. This is workflow "
                "completion, not the wait for a UI operation receipt."
            ),
        )
        parser.add_argument(
            "--wait-selection-mode",
            "--poll-selection-mode",
            dest="poll_selection_mode",
            choices=tuple(SelectionScope.__registry__),
            default=SelectedItems.name,
            help=(f"Selection mode used while waiting on {state_surface_id}."),
        )
        parser.add_argument(
            "--wait-interval-seconds",
            "--poll-interval-seconds",
            dest="poll_interval_seconds",
            type=float,
            default=DEFAULT_WORKFLOW_POLL_INTERVAL_SECONDS,
            help="Advanced delay between bridge receipt checks.",
        )
        parser.add_argument(
            "--wait-timeout-seconds",
            "--poll-timeout-seconds",
            dest="poll_timeout_seconds",
            type=float,
            default=DEFAULT_WORKFLOW_POLL_TIMEOUT_SECONDS,
            help=f"Maximum elapsed time spent waiting on {state_surface_id}.",
        )
        add_ui_connection_options(parser)

    def calls_from_args(
        self,
        args: argparse.Namespace,
    ) -> tuple[McpDevToolCall, ...]:
        return (
            McpDevToolCall(
                self.capability.name,
                selected_workflow_tool_arguments(args),
            ),
        )

    async def _execute_session(
        self,
        session: McpDevStdioSession,
        args: argparse.Namespace,
        *,
        timeout_seconds: float,
        prepared_calls: tuple[McpDevToolCall, ...] | None = None,
    ) -> McpDevToolBatchResponse:
        if not args.poll_state:
            return cast(
                McpDevToolBatchResponse,
                await super()._execute_session(
                    session,
                    args,
                    timeout_seconds=timeout_seconds,
                    prepared_calls=prepared_calls,
                ),
            )

        state_call = McpDevToolCall(
            agent_capabilities.ui_get_state_surface.name,
            state_surface_tool_arguments(
                args,
                surface_id=DatasetListStateSurfaceIdentity.require_value(),
                selection_mode=args.poll_selection_mode,
            ),
        )
        baseline_result = await call_mcp_tool(session, state_call, timeout_seconds)
        baseline_timed_out = baseline_result.has_only_agent_error_code(
            UiBridgeGatewayTimeoutError.agent_error_code
        )
        workflow_call = (
            self.calls_from_args(args)[0]
            if prepared_calls is None
            else prepared_calls[0]
        )
        workflow_result = await call_mcp_tool(
            session,
            workflow_call,
            timeout_seconds,
        )
        results = (
            [workflow_result]
            if baseline_timed_out
            else [baseline_result, workflow_result]
        )
        baseline = WorkflowPollBaseline.from_result(baseline_result)
        poll_completed = False
        poll_count = 0
        target_scope_ids = workflow_result_target_scope_ids(workflow_result)
        transient_poll_error_count = int(baseline_timed_out)
        skip_reason: WorkflowPollSkipReason | None = None
        action_status = workflow_result_action_status(workflow_result)

        if workflow_result_was_accepted(workflow_result):
            operation_id = workflow_result_operation_id(workflow_result)
            if operation_id is None:
                skip_reason = WorkflowPollSkipReason.OPERATION_RECEIPT_MISSING
                poll_status = skip_reason.poll_status
            else:
                receipt_wait_seconds = min(
                    max(args.poll_timeout_seconds, 0.0),
                    120.0,
                )
                receipt_result = await call_mcp_tool(
                    session,
                    McpDevToolCall(
                        agent_capabilities.ui_wait_for_operation_receipt.name,
                        workflow_operation_receipt_tool_arguments(
                            args,
                            operation_id=operation_id,
                        ),
                    ),
                    max(
                        timeout_seconds,
                        receipt_wait_seconds + MCP_TOOL_TIMEOUT_MARGIN_SECONDS,
                    ),
                )
                results.append(receipt_result)
                receipt_skip_reason = workflow_operation_receipt_skip_reason(
                    receipt_result
                )
                if receipt_skip_reason is None:
                    (
                        poll_status,
                        poll_completed,
                        poll_count,
                        transient_poll_error_count,
                    ) = await self._poll_workflow_state(
                        session=session,
                        state_call=state_call,
                        timeout_seconds=timeout_seconds,
                        args=args,
                        events_after=workflow_result_event_sequence(workflow_result),
                        workflow=args.workflow,
                        target_scope_ids=target_scope_ids,
                        baseline=baseline,
                        results=results,
                        transient_poll_error_count=transient_poll_error_count,
                    )
                else:
                    skip_reason = receipt_skip_reason
                    poll_status = skip_reason.poll_status
        else:
            skip_reason = workflow_poll_skip_reason(workflow_result)
            poll_status = skip_reason.poll_status

        results.append(
            workflow_poll_summary_result(
                workflow=args.workflow,
                status=poll_status,
                poll_requested=True,
                poll_completed=poll_completed,
                poll_count=poll_count,
                target_scope_ids=target_scope_ids,
                skip_reason=skip_reason,
                action_status=action_status,
                transient_poll_error_count=transient_poll_error_count,
            )
        )
        return McpDevToolBatchResponse.from_results(
            session.server_spec,
            tuple(results),
        )

    @staticmethod
    async def _poll_workflow_state(
        *,
        session: McpDevStdioSession,
        state_call: McpDevToolCall,
        timeout_seconds: float,
        args: argparse.Namespace,
        events_after: int,
        workflow: str,
        target_scope_ids: tuple[str, ...],
        results: list[McpDevToolResult],
        transient_poll_error_count: int,
        baseline: WorkflowPollBaseline | None = None,
    ) -> tuple[type[WorkflowPollSummaryStatus], bool, int, int]:
        """Re-read the workflow's state each time the session publishes events.

        Starts after the bridge receipt completes; between reads it waits on
        the running UI's session events instead of sleeping.
        """
        policy = WorkflowStatePollPolicy.from_workflow_text(workflow)
        loop = asyncio.get_running_loop()
        poll_deadline = loop.time() + args.poll_timeout_seconds

        async def await_events(after_sequence: int) -> int:
            connection_seconds = (
                args.timeout_ms or DEFAULT_UI_BRIDGE_TIMEOUT_MS
            ) / 1000
            wait_seconds = min(
                max(poll_deadline - loop.time(), 0.0), 0.8 * connection_seconds
            )
            events = await call_mcp_tool(
                session,
                McpDevToolCall(
                    agent_capabilities.ui_session_events.name,
                    ui_request_tool_arguments(
                        args,
                        SessionEventsRequest(
                            after_sequence=after_sequence,
                            timeout_seconds=wait_seconds,
                        ),
                        timeout_ms=args.timeout_ms,
                    ),
                ),
                timeout_seconds + wait_seconds,
            )
            batch = events.decoded_payload_as(SessionEventBatch)
            return after_sequence if batch is None else batch.last_sequence

        poll_count = 0
        terminal_status: type[WorkflowPollSummaryStatus] | None = None
        while True:
            poll_result = await call_mcp_tool(
                session,
                state_call,
                timeout_seconds,
            )
            poll_count += 1
            if poll_result.has_errors():
                if poll_result.has_only_agent_error_code(
                    UiBridgeGatewayTimeoutError.agent_error_code
                ):
                    transient_poll_error_count += 1
                    if loop.time() >= poll_deadline:
                        results.append(poll_result)
                        break
                    events_after = await await_events(events_after)
                    continue
                results.append(poll_result)
                terminal_status = PollFailed
                break
            results.append(poll_result)
            if baseline is None or policy.can_evaluate(poll_result, baseline):
                terminal_status = workflow_poll_terminal_status(
                    poll_result,
                    target_scope_ids=target_scope_ids,
                    policy=policy,
                )
                if terminal_status is not None:
                    break
            if loop.time() >= poll_deadline:
                break
            events_after = await await_events(events_after)

        status = terminal_status or PollTimedOut
        return (
            status,
            status.handle_poll_workflow_state,
            poll_count,
            transient_poll_error_count,
        )

    def render_compact(self, response, args: argparse.Namespace) -> str:
        response = McpDevToolBatchResponse.for_rendering(response)
        summary = next(
            (
                result.first_decoded_payload()
                for result in response.results
                if result.tool == WorkflowPollSummary.tool_name
            ),
            None,
        )
        if summary is None:
            return super().render_compact(response, args)
        lines = [
            f"Workflow: {McpDevOutputRenderer.text(summary.workflow)}",
            (
                "Action: "
                f"{McpDevOutputRenderer.text(summary.action_status)} "
                f"poll={summary.status.name} count={summary.poll_count}"
            ),
        ]
        if summary.target_scope_ids:
            lines.append(f"Targets: {', '.join(summary.target_scope_ids)}")
        summary.append_skip_reason_line(lines)
        lines.extend(McpDevOutputRenderer.diagnostic_lines(response.diagnostic_errors()))
        final_rows = self._final_state_rows(response)
        if final_rows:
            lines.append("Rows:")
            lines.extend(DatasetListStateSurfaceRenderer.row_lines(final_rows))
        return "\n".join(lines)

    @staticmethod
    def _final_state_rows(
        response: McpDevToolBatchResponse,
    ) -> tuple[DatasetRowState, ...]:
        result = next(
            (
                result
                for result in reversed(response.results)
                if result.tool == agent_capabilities.ui_get_state_surface.name
            ),
            None,
        )
        if result is None or result.has_errors():
            return ()

        document = state_surface_document(result)
        if document is None:
            return ()
        return DatasetListStateSurfaceRenderer.state_from_document(document).rows
