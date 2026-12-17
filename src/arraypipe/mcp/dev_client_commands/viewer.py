"""Viewer command declarations."""

from __future__ import annotations

import argparse
from typing import Any

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.viewer import ViewerWindowLayerRetirementRequest
from arraypipe.agent.dto.viewer_window_requests import (
    ViewerWindowLayerIsolationRequest,
    ViewerWindowNavigationRequest,
)
from arraypipe.mcp.dev_client_cli_options import (
    required_viewer_route_key_argument,
    viewer_visible_route_keys_argument,
)
from arraypipe.mcp.dev_client_cli_parsers import (
    parse_json_object,
    parse_navigation_axis_indices,
    request_field_bool_default,
)
from arraypipe.mcp.dev_client_commanding import ViewerRequestCommandSpec
from arraypipe.runtime.viewer.viewer_navigation_controls import (
    ViewerNavigationControlOptions,
)


def _add_tri_state_toggle(
    parser: argparse.ArgumentParser,
    *,
    dest: str,
    request_type: type,
    true_flag: str,
    true_help: str,
    false_flag: str,
    false_help: str,
    none_flag: str,
    none_help: str,
) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        true_flag,
        dest=dest,
        action="store_const",
        const=True,
        default=request_field_bool_default(request_type, dest),
        help=true_help,
    )
    group.add_argument(false_flag, dest=dest, action="store_false", help=false_help)
    group.add_argument(
        none_flag, dest=dest, action="store_const", const=None, help=none_help
    )


class NavigateViewerCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.navigate_viewer_window
    allow_positional_value_after_port_option = True
    request_type = ViewerWindowNavigationRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        self.add_route_key_arguments(
            parser,
            option_help="Target layer route key; alias for the positional route_key.",
        )
        self.add_axis_index_arguments(
            parser,
            help="Route-local semantic axis index; repeat for multiple axes.",
        )
        parser.add_argument(
            "--data-index",
            type=int,
            help=(
                f"{ViewerNavigationControlOptions.DATA_INDEX_SEMANTICS} "
                "so the overlay and feature table highlight stay linked. Omit "
                "--data-index when hiding or deselecting a layer."
            ),
        )
        _add_tri_state_toggle(
            parser,
            dest="visible",
            request_type=ViewerWindowNavigationRequest,
            true_flag="--visible",
            true_help="Show the target layer after navigation.",
            false_flag="--hidden",
            false_help="Hide the target layer after navigation.",
            none_flag="--no-visible-change",
            none_help="Leave target layer visibility unchanged.",
        )
        _add_tri_state_toggle(
            parser,
            dest="selected",
            request_type=ViewerWindowNavigationRequest,
            true_flag="--selected",
            true_help="Select the target layer after navigation.",
            false_flag="--deselected",
            false_help="Deselect the target layer after navigation.",
            none_flag="--no-selection-change",
            none_help="Leave target layer selection unchanged.",
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "route_key": required_viewer_route_key_argument(
                args, args.route_key, args.route_key_option
            ),
            "axis_indices": parse_navigation_axis_indices(args.axis_index),
            "visible": args.visible,
            "selected": args.selected,
            "data_index": args.data_index,
        }


class RetireViewerCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.retire_viewer_window_layers
    request_type = ViewerWindowLayerRetirementRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--expected-producers",
            required=True,
            type=parse_json_object,
            help="JSON route-key mapping to complete producer_identities from viewer state.",
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {"expected_producers": args.expected_producers}


class IsolateViewerCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.isolate_viewer_window_layers
    allow_positional_value_after_port_option = True
    request_type = ViewerWindowLayerIsolationRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("visible_route_keys", nargs="*")
        parser.add_argument("--selected-route-key")
        self.add_axis_index_arguments(
            parser,
            help="Route-local semantic axis index for the selected route.",
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "visible_route_keys": viewer_visible_route_keys_argument(args),
            "selected_route_key": args.selected_route_key,
            "axis_indices": parse_navigation_axis_indices(args.axis_index),
        }
