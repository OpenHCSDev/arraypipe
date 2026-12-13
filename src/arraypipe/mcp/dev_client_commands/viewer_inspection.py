from __future__ import annotations

import argparse

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.viewer import ViewerWindowStateRequest
from arraypipe.agent.dto.viewer_validation_dto import ViewerWindowValidationRequest
from arraypipe.mcp.dev_client_cli_models import ViewerConnectionArguments
from arraypipe.mcp.dev_client_cli_parsers import (
    add_request_field_option,
    extend_required_component_labels,
    parse_required_axis_labels,
    request_factory_parameter,
    request_field_bool_default,
    request_field_parameter,
)
from arraypipe.mcp.dev_client_commanding import ViewerRequestCommandSpec


class ViewerStateCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.get_viewer_window_state

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        cli_factory = ViewerWindowStateRequest.from_cli_fields
        parser.add_argument(
            "--route-key",
            default=request_factory_parameter(cli_factory, "route_key").default,
        )
        parser.add_argument(
            "--no-component-values",
            action="store_false",
            dest="include_component_values",
            default=request_factory_parameter(
                cli_factory,
                "include_component_values",
            ).default,
        )
        parser.add_argument(
            "--max-component-values-per-layer",
            type=int,
            default=request_factory_parameter(
                cli_factory,
                "max_component_values_per_layer",
            ).default,
        )
        parser.add_argument(
            "--no-payload-summaries",
            action="store_false",
            dest="include_payload_summaries",
            default=request_factory_parameter(
                cli_factory,
                "include_payload_summaries",
            ).default,
        )
        parser.add_argument(
            "--max-payload-summaries-per-layer",
            type=int,
            default=request_factory_parameter(
                cli_factory,
                "max_payload_summaries_per_layer",
            ).default,
        )
        parser.add_argument(
            "--include-response",
            action="store_true",
            default=request_factory_parameter(cli_factory, "include_response").default,
        )

    def build_viewer_request(
        self,
        args: argparse.Namespace,
        connection: ViewerConnectionArguments,
    ) -> ViewerWindowStateRequest:
        return ViewerWindowStateRequest.from_cli_fields(
            connection=connection.execution_connection,
            timeout_ms=connection.window_control_timeout_ms,
            route_key=args.route_key,
            include_component_values=args.include_component_values,
            max_component_values_per_layer=args.max_component_values_per_layer,
            include_payload_summaries=args.include_payload_summaries,
            max_payload_summaries_per_layer=args.max_payload_summaries_per_layer,
            include_response=args.include_response,
        )


class ValidateViewerCommandSpec(ViewerRequestCommandSpec):
    capability = agent_capabilities.validate_viewer_window_state

    def configure_viewer_parser(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_option(
            parser,
            ViewerWindowValidationRequest,
            "route_key",
            "--route-key",
        )
        add_request_field_option(
            parser,
            ViewerWindowValidationRequest,
            "expected_layer_count",
            "--expected-layer-count",
        )
        parser.add_argument(
            "--required-axis-label",
            "--required-axis",
            "--require-axis",
            action="append",
            default=list(
                request_field_parameter(
                    ViewerWindowValidationRequest,
                    "required_axis_labels",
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
                    ViewerWindowValidationRequest,
                    "required_component_labels",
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
        parser.add_argument(
            "--allow-zero-payloads",
            action="store_true",
            default=not request_field_bool_default(
                ViewerWindowValidationRequest,
                "require_nonzero_payloads",
            ),
            help="Do not require payload records to contain nonzero data.",
        )
        parser.add_argument(
            "--require-nonzero-payloads",
            dest="allow_zero_payloads",
            action="store_false",
            default=not request_field_bool_default(
                ViewerWindowValidationRequest,
                "require_nonzero_payloads",
            ),
            help="Require nonzero payload records. This is the default.",
        )
        add_request_field_option(
            parser,
            ViewerWindowValidationRequest,
            "include_state",
            "--include-state",
            action="store_true",
        )

    def build_viewer_request(
        self,
        args: argparse.Namespace,
        connection: ViewerConnectionArguments,
    ) -> ViewerWindowValidationRequest:
        return ViewerWindowValidationRequest.from_fields(
            connection=connection.execution_connection,
            timeout_ms=connection.window_control_timeout_ms,
            route_key=args.route_key,
            expected_layer_count=args.expected_layer_count,
            required_axis_labels=parse_required_axis_labels(args.required_axis_label),
            required_component_labels=extend_required_component_labels(
                args.required_component_label,
                require_all_components=args.require_components,
            ),
            require_nonzero_payloads=not args.allow_zero_payloads,
            include_state=args.include_state,
        )
