from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

from formbridge.contracts import AgentCliRequest

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.viewer import ViewerWindowStateRequest
from arraypipe.agent.dto.viewer_validation_dto import ViewerWindowValidationRequest
from arraypipe.mcp.dev_client_cli_parsers import (
    add_bool_flag_pair,
    add_request_factory_option,
    add_request_field_option,
    add_request_field_options,
    extend_required_component_labels,
    parse_required_axis_labels,
    request_field_bool_default,
    request_field_parameter,
)
from arraypipe.mcp.dev_client_commanding import ViewerRequestCommandSpec


class ViewerStateCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.get_viewer_window_state
    request_type = ViewerWindowStateRequest

    def request_factory(self) -> Callable[..., AgentCliRequest]:
        return ViewerWindowStateRequest.from_cli_fields

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        cli_factory = ViewerWindowStateRequest.from_cli_fields
        add_request_factory_option(parser, cli_factory, "route_key", "--route-key")
        add_request_factory_option(
            parser,
            cli_factory,
            "include_component_values",
            "--no-component-values",
            action="store_false",
        )
        add_request_factory_option(
            parser,
            cli_factory,
            "max_component_values_per_layer",
            "--max-component-values-per-layer",
        )
        add_request_factory_option(
            parser,
            cli_factory,
            "include_payload_summaries",
            "--no-payload-summaries",
            action="store_false",
        )
        add_request_factory_option(
            parser,
            cli_factory,
            "max_payload_summaries_per_layer",
            "--max-payload-summaries-per-layer",
        )
        add_request_factory_option(
            parser,
            cli_factory,
            "include_response",
            "--include-response",
            action="store_true",
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "route_key": args.route_key,
            "include_component_values": args.include_component_values,
            "max_component_values_per_layer": args.max_component_values_per_layer,
            "include_payload_summaries": args.include_payload_summaries,
            "max_payload_summaries_per_layer": args.max_payload_summaries_per_layer,
            "include_response": args.include_response,
        }


class ValidateViewerCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.validate_viewer_window_state
    request_type = ViewerWindowValidationRequest

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_options(
            parser,
            ViewerWindowValidationRequest,
            "route_key",
            "expected_layer_count",
        )
        parser.add_argument(
            "--required-axis-label",
            "--required-axis",
            "--require-axis",
            action="append",
            default=list(
                request_field_parameter(
                    ViewerWindowValidationRequest, "required_axis_labels"
                ).default
            ),
            help=(
                "Required axis label; repeat or pass comma/slash-separated labels "
                "such as channel,y,x or channel/y/x."
            ),
        )
        parser.add_argument(
            "--required-component-label",
            "--required-component",
            "--require-component",
            action="append",
            default=list(
                request_field_parameter(
                    ViewerWindowValidationRequest, "required_component_labels"
                ).default
            ),
            help=(
                "Required component metadata label; repeat or pass "
                "comma/slash-separated labels declared by the active axis family."
            ),
        )
        parser.add_argument(
            "--require-components",
            action="store_true",
            help="Require every component label declared by the active axis family.",
        )
        add_bool_flag_pair(
            parser,
            dest="allow_zero_payloads",
            true_flag="--allow-zero-payloads",
            false_flag="--require-nonzero-payloads",
            default=not request_field_bool_default(
                ViewerWindowValidationRequest, "require_nonzero_payloads"
            ),
            true_help="Do not require payload records to contain nonzero data.",
            false_help="Require nonzero payload records. This is the default.",
        )
        add_request_field_option(
            parser,
            ViewerWindowValidationRequest,
            "include_state",
            "--include-state",
            action="store_true",
        )

    def viewer_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {
            "route_key": args.route_key,
            "expected_layer_count": args.expected_layer_count,
            "required_axis_labels": parse_required_axis_labels(args.required_axis_label),
            "required_component_labels": extend_required_component_labels(
                args.required_component_label,
                require_all_components=args.require_components,
            ),
            "require_nonzero_payloads": not args.allow_zero_payloads,
            "include_state": args.include_state,
        }
