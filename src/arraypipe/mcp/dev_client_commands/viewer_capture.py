from __future__ import annotations

import argparse
from typing import Any

from formbridge.services.window_snapshot import WindowSnapshotCaptureScope

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.viewer import (
    ViewerNativeViewportPresentation,
    ViewerWindowSnapshotRequest,
)
from arraypipe.agent.dto.viewer_sample_roi_dto import ViewerWindowImageSampleRequest
from arraypipe.agent.dto.viewer_window_requests import ViewerWindowViewportRequest
from arraypipe.mcp.dev_client_cli_models import ViewerConnectionArguments
from arraypipe.mcp.dev_client_cli_options import viewer_route_key_argument
from arraypipe.mcp.dev_client_cli_parsers import (
    add_bool_flag_pair,
    add_request_field_option,
    add_request_field_options,
    axis_indices_tool_argument,
    request_field_bool_default,
    request_field_string_default,
)
from arraypipe.mcp.dev_client_commanding import ViewerRequestCommandSpec


class SnapshotViewerCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.viewer_snapshot_window
    request_type = ViewerWindowSnapshotRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_options(parser, ViewerWindowSnapshotRequest, "output_dir_path")
        parser.add_argument(
            "--capture-scope",
            choices=tuple(scope.value for scope in WindowSnapshotCaptureScope),
            default=request_field_string_default(
                ViewerWindowSnapshotRequest, "capture_scope"
            ),
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "output_dir_path": args.output_dir_path,
            "capture_scope": args.capture_scope,
        }


class SampleViewerImageCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.sample_viewer_window_image
    allow_positional_value_after_port_option = True
    request_type = ViewerWindowImageSampleRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        self.add_route_key_arguments(
            parser,
            option_help="Image layer route key; alias for the positional route_key.",
        )
        self.add_axis_index_arguments(parser, include_axis_indices=True)
        add_request_field_options(
            parser,
            ViewerWindowImageSampleRequest,
            "y",
            "x",
            "height",
            "width",
            "max_array_elements",
        )
        add_bool_flag_pair(
            parser,
            dest="include_array_values",
            true_flag="--include-array-values",
            false_flag="--no-array-values",
            default=request_field_bool_default(
                ViewerWindowImageSampleRequest, "include_array_values"
            ),
            true_help="Include raw sampled pixel values in the response.",
            false_help="Return image stats and sample bounds without sampled pixel values.",
        )
        add_request_field_option(
            parser,
            ViewerWindowImageSampleRequest,
            "max_records",
            "--max-records",
            "--limit",
        )

    def build_viewer_request(
        self,
        args: argparse.Namespace,
        connection: ViewerConnectionArguments,
    ) -> ViewerWindowImageSampleRequest:
        return ViewerWindowImageSampleRequest.from_fields(
            connection=connection.execution_connection,
            timeout_ms=connection.window_control_timeout_ms,
            route_key=viewer_route_key_argument(
                args, args.route_key, args.route_key_option
            ),
            axis_indices=axis_indices_tool_argument(args),
            y=args.y,
            x=args.x,
            height=args.height,
            width=args.width,
            include_array_values=args.include_array_values,
            max_array_elements=args.max_array_elements,
            max_records=args.max_records,
        )


class SetViewerViewportCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.set_viewer_viewport
    allow_positional_value_after_port_option = True
    request_type = ViewerWindowViewportRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--center",
            action="append",
            required=True,
            metavar="FLOAT",
            help=(
                "Native 2D camera center as three world coordinates; "
                "repeat for y/x or pass all three members."
            ),
        )
        parser.add_argument(
            "--zoom",
            type=float,
            help="Positive canvas-per-world zoom; omit to preserve the current zoom.",
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        center = tuple(float(value) for value in args.center)
        if len(center) == 2:
            center = (0.0, center[0], center[1])
        if len(center) != 3:
            raise SystemExit("--center requires two or three finite world coordinates.")
        return {
            "presentation": ViewerNativeViewportPresentation(
                center=center,
                zoom=args.zoom if args.zoom is not None else 1.0,
            )
        }
