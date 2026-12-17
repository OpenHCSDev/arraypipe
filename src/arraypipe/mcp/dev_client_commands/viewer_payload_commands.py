from __future__ import annotations

import argparse
from typing import Any

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.viewer_measurement_dto import ViewerWindowIntensityWindowRequest
from arraypipe.agent.dto.viewer_sample_roi_dto import ViewerWindowRoiSummaryRequest
from arraypipe.agent.dto.viewer_window_requests import ViewerWindowPayloadRequest
from arraypipe.mcp.dev_client_cli_models import ViewerConnectionArguments
from arraypipe.mcp.dev_client_cli_options import (
    required_viewer_route_key_argument,
    viewer_route_key_argument,
)
from arraypipe.mcp.dev_client_cli_parsers import (
    add_bool_flag_pair,
    add_request_field_option,
    add_request_field_options,
    axis_indices_tool_argument,
    axis_indices_wire_argument,
    parse_navigation_axis_indices,
)
from arraypipe.mcp.dev_client_commanding import ViewerRequestCommandSpec


class ViewerPayloadsCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.get_viewer_window_payloads
    request_type = ViewerWindowPayloadRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_options(
            parser,
            ViewerWindowPayloadRequest,
            "route_key",
            "max_array_elements",
            "max_shape_payloads",
        )
        self.add_axis_index_arguments(parser, include_axis_indices=True)
        add_bool_flag_pair(
            parser,
            dest="include_array_values",
            true_flag="--include-array-values",
            false_flag="--no-array-values",
            default=None,
        )
        add_bool_flag_pair(
            parser,
            dest="include_shape_payloads",
            true_flag="--include-shape-payloads",
            false_flag="--no-shape-payloads",
            default=None,
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "route_key": args.route_key,
            "axis_indices": axis_indices_wire_argument(args),
            "include_array_values": args.include_array_values,
            "max_array_elements": args.max_array_elements,
            "include_shape_payloads": args.include_shape_payloads,
            "max_shape_payloads": args.max_shape_payloads,
        }


class ViewerRoisCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.summarize_viewer_window_rois
    allow_positional_value_after_port_option = True
    request_type = ViewerWindowRoiSummaryRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        self.add_route_key_arguments(
            parser,
            positional_help="Optional ROI/shapes route key; omitted summarizes all ROI layers.",
            option_help="Optional ROI/shapes route key; alias for the positional route_key.",
        )
        self.add_axis_index_arguments(parser, include_axis_indices=True)
        add_request_field_option(
            parser,
            ViewerWindowRoiSummaryRequest,
            "max_rois",
            "--max-rois",
            "--limit",
            dest="max_rois",
        )
        add_request_field_options(parser, ViewerWindowRoiSummaryRequest, "max_examples")

    def build_viewer_request(
        self,
        args: argparse.Namespace,
        connection: ViewerConnectionArguments,
    ) -> ViewerWindowRoiSummaryRequest:
        return ViewerWindowRoiSummaryRequest.from_fields(
            connection=connection.execution_connection,
            timeout_ms=connection.window_control_timeout_ms,
            route_key=viewer_route_key_argument(
                args, args.route_key, args.route_key_option
            ),
            axis_indices=axis_indices_tool_argument(args),
            max_rois=args.max_rois,
            max_examples=args.max_examples,
        )


class ViewerIntensityWindowCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.apply_viewer_intensity_window
    allow_positional_value_after_port_option = True
    request_type = ViewerWindowIntensityWindowRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        self.add_route_key_arguments(
            parser,
            option_help="Target image route key; alias for the positional route_key.",
        )
        self.add_axis_index_arguments(
            parser,
            help=(
                "Semantic route coordinate selector; repeat for multiple axes. "
                "Omit to include every real payload coordinate on the route."
            ),
        )
        add_request_field_options(
            parser,
            ViewerWindowIntensityWindowRequest,
            "low_percentile",
            "high_percentile",
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "route_key": required_viewer_route_key_argument(
                args, args.route_key, args.route_key_option
            ),
            "axis_indices": parse_navigation_axis_indices(args.axis_index),
            "low_percentile": args.low_percentile,
            "high_percentile": args.high_percentile,
        }
