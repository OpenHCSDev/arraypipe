"""UI bridge command declarations."""

from __future__ import annotations

import argparse

from arraypipe.mcp.dev_client_command_base import (
    CapabilityBackedCommandSpec,
    McpDevCommandSpec,
)

from formbridge.bridge.dto import (
    UiActionInvokeRequest,
    UiCodeDocumentApplyRequest,
    UiCodeDocumentRequest,
    UiCodeDocumentValidationRequest,
    UiWidgetActionInvokeRequest,
)

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.mcp.dev_client_call_models import McpDevToolCall
from arraypipe.mcp.dev_client_cli_parsers import (
    add_code_document_source_options,
    code_document_source_from_args,
    parse_json_object,
)
from arraypipe.mcp.dev_client_commanding import (
    StdinSourceCommandSpec,
    UiRequestCommandSpec,
)


class CallCommandSpec(McpDevCommandSpec):
    command = "call"
    help = "Call one MCP tool."

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("tool_name")
        parser.add_argument(
            "--arguments",
            default="{}",
            type=parse_json_object,
            help="JSON object passed as the MCP tool arguments.",
        )

    def calls_from_args(
        self,
        args: argparse.Namespace,
    ) -> tuple[McpDevToolCall, ...]:
        return (
            McpDevToolCall(
                args.tool_name,
                args.arguments,
            ),
        )

    def render_compact(self, response, args: argparse.Namespace) -> str:
        command_spec = CapabilityBackedCommandSpec.for_capability_name(args.tool_name)
        if command_spec is None:
            return super().render_compact(response, args)
        return command_spec.render_call_result(response)


class CodeDocumentCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_get_code_document

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("document_id")
        parser.add_argument("--selection-mode", default="selected")
        cleanliness = parser.add_mutually_exclusive_group()
        cleanliness.add_argument(
            "--clean",
            dest="clean",
            action="store_true",
            default=True,
            help="Read sparse clean source.",
        )
        cleanliness.add_argument(
            "--full",
            dest="clean",
            action="store_false",
            help="Read full resolved source, including defaults and inherited values.",
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiCodeDocumentRequest:
        return UiCodeDocumentRequest.from_fields(
            document_id=args.document_id,
            selection_mode=args.selection_mode,
            clean=args.clean,
        )


class ValidateCodeDocumentCommandSpec(
    StdinSourceCommandSpec, UiRequestCommandSpec
):
    capability = agent_capabilities.ui_validate_code_document

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("document_id")
        add_code_document_source_options(parser)
        parser.add_argument("--base-revision-token")

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiCodeDocumentValidationRequest:
        return UiCodeDocumentValidationRequest.from_fields(
            document_id=args.document_id,
            source=code_document_source_from_args(args),
            base_revision_token=args.base_revision_token,
        )


class ApplyCodeDocumentCommandSpec(StdinSourceCommandSpec, UiRequestCommandSpec):
    capability = agent_capabilities.ui_apply_code_document

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("document_id")
        add_code_document_source_options(parser)
        parser.add_argument("--base-revision-token", required=True)
        parser.add_argument(
            "--no-confirmation",
            action="store_true",
            help="Set require_confirmation=False and allow the mutation to proceed.",
        )
        parser.add_argument("--snapshot-label")
        parser.add_argument("--apply-if-time-traveling", action="store_true")
        parser.add_argument("--request-token")

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiCodeDocumentApplyRequest:
        return UiCodeDocumentApplyRequest.from_fields(
            document_id=args.document_id,
            source=code_document_source_from_args(args),
            base_revision_token=args.base_revision_token,
            require_confirmation=not args.no_confirmation,
            snapshot_label=args.snapshot_label,
            apply_if_time_traveling=args.apply_if_time_traveling,
            request_token=args.request_token,
        )


class InvokeActionCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_invoke_action

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("widget_id")
        parser.add_argument("action_id")
        parser.add_argument(
            "--target-scope-id",
            action="append",
            default=[],
            help="Target scope id from actions output; repeat for multiple targets.",
        )
        parser.add_argument("--observed-selection-revision-token")
        parser.add_argument("--request-token")
        parser.add_argument(
            "--no-confirmation",
            action="store_true",
            help="Set require_confirmation=False and allow confirmed actions to proceed.",
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiActionInvokeRequest:
        return UiActionInvokeRequest.from_fields(
            widget_id=args.widget_id,
            action_id=args.action_id,
            target_scope_ids=args.target_scope_id,
            observed_selection_revision_token=args.observed_selection_revision_token,
            request_token=args.request_token,
            require_confirmation=not args.no_confirmation,
        )


class InvokeWidgetActionCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_invoke_widget_action

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("window_id")
        parser.add_argument("path_id")
        parser.add_argument("--action-kind", default="auto")
        parser.add_argument("--target-index", type=int)
        parser.add_argument("--create-if-missing", action="store_true")
        parser.add_argument("--request-token")

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiWidgetActionInvokeRequest:
        return UiWidgetActionInvokeRequest.from_fields(
            window_id=args.window_id,
            path_id=args.path_id,
            action_kind=args.action_kind,
            target_index=args.target_index,
            create_if_missing=args.create_if_missing,
            request_token=args.request_token,
        )
