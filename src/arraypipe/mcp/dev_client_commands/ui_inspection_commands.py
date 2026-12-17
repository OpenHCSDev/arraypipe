from __future__ import annotations

import argparse

from formbridge.bridge.dto import (
    UiStateSurfaceRequest,
    UiWidgetTreeRequest,
    UiWindowSnapshotRequest,
)
from formbridge.selection import AllItems, SelectionScope
from formbridge.services.window_snapshot import (
    WindowSnapshotCaptureScope,
    WindowSnapshotFrameCondition,
)
from python_introspect import JsonValue

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.authoring.ui_identities import DatasetListStateSurfaceIdentity
from arraypipe.mcp.dev_client_call_models import McpDevToolCall
from arraypipe.mcp.dev_client_cli_options import ui_tool_arguments
from arraypipe.mcp.dev_client_cli_parsers import add_request_field_option
from arraypipe.mcp.dev_client_commanding import UiRequestCommandSpec
from arraypipe.mcp.dev_client_render_options import (
    JsonWidgetTree,
    OutlineWidgetTree,
    WidgetTreeOutputFormat,
)
from arraypipe.mcp.dev_client_renderers.ui_bridge import UiSmokeRenderer
from arraypipe.mcp.dev_client_command_base import McpDevCommandSpec
from arraypipe.mcp.dev_client_cli_models import add_ui_connection_options


class StateSurfaceCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_get_state_surface

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "surface_id",
            nargs="?",
            default=DatasetListStateSurfaceIdentity.require_value(),
        )
        parser.add_argument(
            "--selection-mode",
            choices=tuple(SelectionScope.__registry__),
            default=AllItems.name,
        )
        parser.add_argument("--base-revision-token")

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiStateSurfaceRequest:
        return UiStateSurfaceRequest.from_fields(
            surface_id=args.surface_id,
            selection_mode=args.selection_mode,
            base_revision_token=args.base_revision_token,
        )


class WidgetTreeCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_get_widget_tree

    def configure_json_option(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--json",
            dest="output",
            action="store_const",
            const=JsonWidgetTree.name,
            help="Alias for --output json.",
        )

    def requests_json_output(self, args: argparse.Namespace) -> bool:
        return WidgetTreeOutputFormat.named(args.output).is_json

    @staticmethod
    def _effective_max_depth(args: argparse.Namespace) -> int | None:
        if args.max_depth is not None:
            return args.max_depth
        return 8

    @staticmethod
    def _effective_max_nodes(args: argparse.Namespace) -> int | None:
        if args.max_nodes is not None:
            return args.max_nodes
        return WidgetTreeOutputFormat.named(args.output).default_max_nodes

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("window_id")
        parser.add_argument("--maximum-text-length", type=int, default=120)
        parser.add_argument("--maximum-item-model-nodes", type=int, default=512)
        parser.add_argument("--max-depth", type=int)
        parser.add_argument("--max-nodes", type=int)
        parser.add_argument("--create-if-missing", action="store_true")
        parser.add_argument(
            "--output",
            choices=tuple(WidgetTreeOutputFormat.__registry__),
            default=OutlineWidgetTree.name,
            help="Render JSON or a clean indented widget outline.",
        )
        parser.add_argument(
            "--include-non-actionable",
            action="store_true",
            help="Include non-actionable widget branches instead of actionable paths only.",
        )
        parser.add_argument(
            "--actionable-only",
            action="store_true",
            help="Return only actionable widget paths.",
        )
        parser.add_argument(
            "--include-tree",
            action="store_true",
            help="Include the bounded nested widget tree in addition to actionable summaries.",
        )
        parser.add_argument(
            "--full-actions",
            action="store_true",
            help="Return full UiWidgetActionSummary rows instead of compact action rows.",
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiWidgetTreeRequest:
        return UiWidgetTreeRequest.from_fields(
            window_id=args.window_id,
            create_if_missing=args.create_if_missing,
            maximum_text_length=args.maximum_text_length,
            maximum_item_model_nodes=args.maximum_item_model_nodes,
            actionable_only=(
                True
                if args.actionable_only
                else (
                    WidgetTreeOutputFormat.named(args.output).answer_shows_whole_tree(args)
                )
            ),
            include_tree=(
                args.include_tree
                or WidgetTreeOutputFormat.named(args.output).shows_whole_tree
            ),
            max_depth=self._effective_max_depth(args),
            max_nodes=self._effective_max_nodes(args),
        )

    def tool_arguments(
        self,
        args: argparse.Namespace,
    ) -> dict[str, JsonValue]:
        arguments = super().tool_arguments(args)
        arguments["compact_actions"] = not args.full_actions
        return arguments


class WindowSnapshotCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_snapshot_window

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("window_id")
        add_request_field_option(
            parser,
            UiWindowSnapshotRequest,
            "output_dir_path",
            "--output-dir-path",
        )
        parser.add_argument(
            "--capture-scope",
            choices=tuple(scope.value for scope in WindowSnapshotCaptureScope),
            default=WindowSnapshotCaptureScope.WINDOW.value,
        )
        parser.add_argument("--create-if-missing", action="store_true")
        parser.add_argument(
            "--frame-condition",
            choices=tuple(
                condition.value for condition in WindowSnapshotFrameCondition
            ),
            default=WindowSnapshotFrameCondition.IMMEDIATE.value,
        )
        add_request_field_option(
            parser,
            UiWindowSnapshotRequest,
            "observation_timeout_s",
            "--observation-timeout-s",
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiWindowSnapshotRequest:
        return UiWindowSnapshotRequest.from_fields(
            window_id=args.window_id,
            output_dir_path=args.output_dir_path,
            capture_scope=args.capture_scope,
            create_if_missing=args.create_if_missing,
            frame_condition=args.frame_condition,
            observation_timeout_s=args.observation_timeout_s,
        )


class UiSmokeCommandSpec(McpDevCommandSpec):
    command = "ui-smoke"
    help = "Call health plus UI bridge status, bridge list, and window list."

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        add_ui_connection_options(parser)

    def calls_from_args(
        self,
        args: argparse.Namespace,
    ) -> tuple[McpDevToolCall, ...]:
        connection_arguments = ui_tool_arguments(args, timeout_ms=args.timeout_ms)
        return (
            McpDevToolCall(agent_capabilities.health_check.name, {}),
            McpDevToolCall(
                agent_capabilities.ui_bridge_status.name, connection_arguments
            ),
            McpDevToolCall(agent_capabilities.ui_list_bridges.name, {}),
            McpDevToolCall(
                agent_capabilities.ui_list_windows.name, connection_arguments
            ),
        )

    def render_compact(self, response, args: argparse.Namespace) -> str:

        del args
        return UiSmokeRenderer.render(response)
