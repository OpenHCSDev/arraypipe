from __future__ import annotations

import argparse
from typing import ClassVar

from arraypipe.mcp.dev_client_command_base import SingleToolCommandSpec
from python_introspect import JsonValue, to_jsonable

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.execution import ExecutionConnectionSpec
from arraypipe.agent.dto.pipeline import (
    PipelineSourceRenderRequest,
    PipelineValidationRequest,
)
from arraypipe.mcp.dev_client_call_models import McpDevToolCall
from arraypipe.mcp.dev_client_cli_options import McpToolArguments
from arraypipe.mcp.dev_client_cli_parsers import (
    add_pipeline_source_options,
    parse_json_object,
    parse_required_axis_labels,
    pipeline_source_from_args,
)
from arraypipe.mcp.dev_client_commanding import (
    SessionOnlyCommandSpec,
    StdinSourceCommandSpec,
)
from arraypipe.mcp.dev_client_models import McpDevToolBatchResponse
from arraypipe.mcp.dev_client_render_options import CodeDocumentRenderOptions
from arraypipe.mcp.dev_client_renderers.pipeline import (
    ExecuteSourceRenderer,
    PipelineDraftStepRenderer,
)
from arraypipe.mcp.dev_client_sessions import McpDevStdioSession
from arraypipe.mcp.dev_client_socket_sessions import call_mcp_tool
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from arraypipe.agent.dto.session import DatasetListState, DatasetRowState
from arraypipe.execution.orchestrator_states import (
    OrchestratorCompileFailed,
    OrchestratorInitFailed,
)
from arraypipe.mcp.dev_client_models import McpDevToolResult


EVENT_WAIT_SECONDS = 5.0


class DatasetStage(ABC):
    """One step of the dataset workflow and when a dataset row has finished it."""

    capability: ClassVar[type]

    @classmethod
    @abstractmethod
    def finished(cls, row: DatasetRowState) -> bool: ...

    @classmethod
    @abstractmethod
    def succeeded(cls, row: DatasetRowState) -> bool: ...

    @classmethod
    async def explain_failure(cls, journey: SessionJourney, started_sequence: int) -> None:
        """Put why the stage failed into the journey: the session publishes it as an event."""

        await journey.call(
            agent_capabilities.session_events,
            {"after_sequence": started_sequence, "timeout_seconds": 0.0},
        )

    @classmethod
    def handle_run_source(cls, wait_for_run: bool):
        """Dispatch behavior for run_source."""
        return False


class InitializeStage(DatasetStage):
    capability = agent_capabilities.initialize_datasets

    @classmethod
    def finished(cls, row: DatasetRowState) -> bool:
        return not row.init_pending and (
            row.initialized or row.orchestrator_state == OrchestratorInitFailed.name
        )

    @classmethod
    def succeeded(cls, row: DatasetRowState) -> bool:
        return row.initialized


class CompileStage(DatasetStage):
    capability = agent_capabilities.compile_datasets

    @classmethod
    def finished(cls, row: DatasetRowState) -> bool:
        return not row.compile_pending and (
            row.compiled or row.orchestrator_state == OrchestratorCompileFailed.name
        )

    @classmethod
    def succeeded(cls, row: DatasetRowState) -> bool:
        return row.compiled


class RunStage(DatasetStage):
    capability = agent_capabilities.run_datasets

    @classmethod
    def finished(cls, row: DatasetRowState) -> bool:
        return row.has_terminal_status and not row.execution_active

    @classmethod
    def succeeded(cls, row: DatasetRowState) -> bool:
        return row.terminal_status == "complete"

    @classmethod
    async def explain_failure(cls, journey: SessionJourney, started_sequence: int) -> None:
        """A finished run's error is on its dataset row."""

    @classmethod
    def handle_run_source(cls, wait_for_run: bool):
        return not wait_for_run


@dataclass(slots=True)
class SessionJourney:
    """The calls of one journey, kept in order for rendering."""

    session: McpDevStdioSession
    timeout_seconds: float
    results: list[McpDevToolResult]

    async def call(self, capability, arguments: dict[str, JsonValue]) -> McpDevToolResult:
        result = await call_mcp_tool(
            self.session,
            McpDevToolCall(capability.name, McpToolArguments.from_payload(arguments)),
            self.timeout_seconds,
        )
        self.results.append(result)
        return result

    async def dataset_rows(self) -> tuple[DatasetRowState, ...]:
        """The session's dataset rows, in the order they were added."""

        result = await call_mcp_tool(
            self.session,
            McpDevToolCall(agent_capabilities.session_datasets.name, {}),
            self.timeout_seconds,
        )
        state = result.decoded_payload_as(DatasetListState)
        if state is None:
            return ()
        return tuple(state.rows)

    async def dataset_row(self, scope_id: str) -> DatasetRowState | None:
        return next(
            (row for row in await self.dataset_rows() if row.scope_id == scope_id),
            None,
        )

    async def wait_for(
        self,
        stage: type[DatasetStage],
        scope_id: str,
        *,
        after_sequence: int,
        timeout_seconds: float,
    ) -> DatasetRowState | None:
        """Follow session events until ``stage`` has finished for the dataset."""

        deadline = time.monotonic() + timeout_seconds
        sequence = after_sequence
        while True:
            row = await self.dataset_row(scope_id)
            if row is not None and stage.finished(row):
                return row
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return row
            events = await call_mcp_tool(
                self.session,
                McpDevToolCall(
                    agent_capabilities.session_events.name,
                    {
                        "after_sequence": sequence,
                        "timeout_seconds": min(EVENT_WAIT_SECONDS, remaining),
                    },
                ),
                self.timeout_seconds + EVENT_WAIT_SECONDS,
            )
            batch = events.first_decoded_payload()
            if batch is not None:
                sequence = batch.last_sequence

    async def run_source(
        self,
        *,
        root: str,
        pipeline_source: str,
        connection: ExecutionConnectionSpec,
        wait_for_run: bool,
        stage_timeout_seconds: float,
    ) -> None:
        """Add ``root``, give it ``pipeline_source``, initialize, compile and run it."""

        connected = await self.call(
            agent_capabilities.connect_server, connection.tool_arguments()
        )
        if _rejected(connected):
            return
        added = await self.call(agent_capabilities.add_datasets, {"roots": [root]})
        if _rejected(added):
            return
        # A resident session may already hold ``root``; adding it again adds nothing.
        dataset_root = Path(root).resolve()
        (scope_id, *_rest) = (
            row.scope_id
            for row in await self.dataset_rows()
            if Path(row.root).resolve() == dataset_root
        )
        piped = await self.call(
            agent_capabilities.set_dataset_pipeline,
            {"scope_id": scope_id, "pipeline_source": pipeline_source},
        )
        if _rejected(piped):
            return
        for stage in (InitializeStage, CompileStage, RunStage):
            started = await self.call(stage.capability, {"scope_ids": [scope_id]})
            if _rejected(started):
                return
            if stage.handle_run_source(wait_for_run):
                return
            started_sequence = started.first_decoded_payload().event_sequence
            row = await self.wait_for(
                stage,
                scope_id,
                after_sequence=started_sequence,
                timeout_seconds=stage_timeout_seconds,
            )
            if row is None or not stage.succeeded(row):
                await stage.explain_failure(self, started_sequence)
                break
        await self.call(agent_capabilities.session_datasets, {})


def _rejected(result: McpDevToolResult) -> bool:
    payload = result.first_decoded_payload()
    return payload is None or bool(payload.errors)



class DraftPipelineStepCommandSpec(SessionOnlyCommandSpec):
    command = "draft-pipeline-step"
    help = (
        "Create, add one FunctionStep, validate, and render a draft in one MCP session."
    )

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("function_id")
        parser.add_argument("--name")
        parser.add_argument("--kwargs")
        parser.add_argument("--step-config-overrides")
        parser.add_argument("--step-id")
        parser.add_argument("--description")
        parser.add_argument("--disabled", action="store_true")
        parser.add_argument("--debug-pause", action="store_true")
        parser.add_argument("--index", type=int)
        cleanliness = parser.add_mutually_exclusive_group()
        cleanliness.add_argument(
            "--clean",
            dest="clean",
            action="store_true",
            default=True,
            help="Render sparse clean source.",
        )
        cleanliness.add_argument(
            "--full",
            dest="clean",
            action="store_false",
            help="Render full resolved source.",
        )
        CodeDocumentRenderOptions.configure_cli_parser(parser)

    async def _execute_session(
        self,
        session: McpDevStdioSession,
        args: argparse.Namespace,
        *,
        timeout_seconds: float,
        prepared_calls: tuple[McpDevToolCall, ...] | None = None,
    ) -> McpDevToolBatchResponse:
        del prepared_calls
        create_result = await call_mcp_tool(
            session,
            McpDevToolCall(agent_capabilities.create_pipeline.name, {}),
            timeout_seconds,
        )
        results = [create_result]
        create_payload = create_result.first_decoded_payload()
        pipeline_id = None if create_payload is None else create_payload.pipeline_id
        if pipeline_id is not None:
            add_arguments: dict[str, JsonValue] = {
                "pipeline_id": pipeline_id,
                "function_id": args.function_id,
                "name": args.name,
                "kwargs": None if args.kwargs is None else parse_json_object(args.kwargs),
                "step_config_overrides": (
                    None
                    if args.step_config_overrides is None
                    else parse_json_object(args.step_config_overrides)
                ),
                "step_id": args.step_id,
                "description": args.description,
                "enabled": not args.disabled,
                "debug_pause": args.debug_pause,
                "index": args.index,
            }
            results.append(
                await call_mcp_tool(
                    session,
                    McpDevToolCall(
                        agent_capabilities.add_function_step.name,
                        add_arguments,
                    ),
                    timeout_seconds,
                )
            )
            results.append(
                await call_mcp_tool(
                    session,
                    McpDevToolCall(
                        agent_capabilities.validate_pipeline.name,
                        to_jsonable(PipelineValidationRequest(pipeline_id=pipeline_id)),
                    ),
                    timeout_seconds,
                )
            )
            if not args.no_source:
                results.append(
                    await call_mcp_tool(
                        session,
                        McpDevToolCall(
                            agent_capabilities.render_pipeline_source.name,
                            to_jsonable(
                                PipelineSourceRenderRequest(
                                    pipeline_id=pipeline_id,
                                    clean=args.clean,
                                )
                            ),
                        ),
                        timeout_seconds,
                    )
                )
        return McpDevToolBatchResponse.from_results(session.server_spec, tuple(results))

    def render_compact(self, response, args: argparse.Namespace) -> str:
        return PipelineDraftStepRenderer.render(
            response,
            CodeDocumentRenderOptions(max_source_chars=args.max_source_chars),
        )


class ArtifactPlanCommandSpec(StdinSourceCommandSpec, SingleToolCommandSpec):
    capability = agent_capabilities.inspect_pipeline_source_artifact_plan
    default_timeout_seconds: ClassVar[float] = 60.0

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("dataset_path")
        add_pipeline_source_options(parser)
        parser.add_argument(
            "--axis-filter",
            action="append",
            default=[],
            help=(
                "Partition-axis value to inspect; repeat or pass comma/slash-separated "
                "values."
            ),
        )
        parser.add_argument("--global-config-id")

    def tool_arguments(
        self,
        args: argparse.Namespace,
    ) -> dict[str, JsonValue]:
        axis_filter = parse_required_axis_labels(args.axis_filter)
        return McpToolArguments.from_payload(
            {
                "dataset_path": args.dataset_path,
                "pipeline_source": pipeline_source_from_args(args),
                "axis_filter": axis_filter or None,
                "global_config_id": args.global_config_id,
            }
        )


class ExecuteSourceCommandSpec(StdinSourceCommandSpec, SessionOnlyCommandSpec):
    command = "execute-source"
    help = (
        "Add a dataset to the headless session, set its pipeline source, then "
        "initialize, compile and run it."
    )
    default_timeout_seconds: ClassVar[float] = 120.0

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("dataset_path")
        add_pipeline_source_options(parser)
        parser.add_argument("--host", default=ExecutionConnectionSpec().host)
        parser.add_argument("--port", type=int)
        parser.add_argument("--transport-mode")
        persistence = parser.add_mutually_exclusive_group()
        persistence.add_argument(
            "--persistent",
            dest="persistent",
            action="store_true",
            default=ExecutionConnectionSpec().persistent,
        )
        persistence.add_argument(
            "--non-persistent",
            dest="persistent",
            action="store_false",
        )
        wait_group = parser.add_mutually_exclusive_group()
        wait_group.add_argument(
            "--wait",
            dest="wait",
            action="store_true",
            default=True,
            help="Follow the run to its terminal status before returning.",
        )
        wait_group.add_argument(
            "--no-wait",
            dest="wait",
            action="store_false",
            help="Return once the run is accepted; follow it with session-events.",
        )
        parser.add_argument(
            "--stage-timeout-ms",
            type=int,
            default=600_000,
            help="Bound for each of initialize, compile and run.",
        )

    async def _execute_session(
        self,
        session: McpDevStdioSession,
        args: argparse.Namespace,
        *,
        timeout_seconds: float,
        prepared_calls: tuple[McpDevToolCall, ...] | None = None,
    ) -> McpDevToolBatchResponse:
        del prepared_calls
        journey = SessionJourney(session, timeout_seconds, [])
        await journey.run_source(
            root=args.dataset_path,
            pipeline_source=pipeline_source_from_args(args),
            connection=ExecutionConnectionSpec.from_fields(
                host=args.host,
                port=args.port,
                transport_mode=args.transport_mode,
                persistent=args.persistent,
            ),
            wait_for_run=args.wait,
            stage_timeout_seconds=args.stage_timeout_ms / 1000,
        )
        return McpDevToolBatchResponse.from_results(
            session.server_spec, tuple(journey.results)
        )

    def render_compact(self, response, args: argparse.Namespace) -> str:
        del args
        return ExecuteSourceRenderer.render(response)
