from __future__ import annotations

import argparse

from formbridge.bridge.dto import (
    AllFields,
    UiObjectStateFieldFilter,
    UiObjectStateFieldHelpQuery,
    UiObjectStateFieldListQuery,
    UiObjectStateFieldMutationRequest,
    UiObjectStateScopeListRequest,
)

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.mcp.dev_client_call_models import McpDevCliUsageError
from arraypipe.mcp.dev_client_cli_parsers import (
    add_object_state_field_filter_options,
    parse_cli_json_value,
)
from arraypipe.mcp.dev_client_commanding import UiRequestCommandSpec


class ObjectStateScopeQueryCommandSpec(UiRequestCommandSpec):
    """Shared scope-selection and field-filter options for ObjectState queries."""

    def configure_scope_query_options(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "scope_ids",
            nargs="*",
            help="Optional ObjectState scope id(s); equivalent to repeated --scope-id.",
        )
        parser.add_argument(
            "--scope-id",
            action="append",
            default=[],
            help="ObjectState scope id; repeat to inspect multiple scopes.",
        )
        parser.add_argument("--include-system-scopes", action="store_true")
        add_object_state_field_filter_options(parser)
        parser.add_argument("--field-offset", type=int, default=0)

    @staticmethod
    def resolved_scope_ids(args: argparse.Namespace) -> tuple[str, ...]:
        return tuple(dict.fromkeys([*args.scope_ids, *args.scope_id]))


class ObjectStateFieldTargetCommandSpec(UiRequestCommandSpec):
    """Shared scope_id / field_path / window_id arguments for single-field commands."""

    def configure_field_target_options(
        self,
        parser: argparse.ArgumentParser,
        *,
        scope_help: str | None = None,
        field_help: str | None = None,
        scope_option_help: str | None = None,
    ) -> None:
        parser.add_argument("scope_id", nargs="?", help=scope_help)
        parser.add_argument("field_path", nargs="?", help=field_help)
        parser.add_argument(
            "--scope-id", dest="scope_id_option", help=scope_option_help
        )
        parser.add_argument(
            "--field-path",
            "--path",
            dest="field_path_option",
        )
        parser.add_argument("--window-id")


class ObjectStateScopesCommandSpec(ObjectStateScopeQueryCommandSpec):
    capability = agent_capabilities.ui_list_object_state_scopes

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        self.configure_scope_query_options(parser)
        parser.add_argument("--include-fields", action="store_true")
        parser.add_argument("--include-field-values", action="store_true")
        parser.add_argument(
            "--field-limit",
            "--max-fields",
            dest="field_limit",
            type=int,
            default=200,
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiObjectStateScopeListRequest:
        return UiObjectStateScopeListRequest.from_fields(
            scope_ids=self.resolved_scope_ids(args),
            include_system_scopes=args.include_system_scopes,
            include_fields=args.include_fields,
            include_field_values=args.include_field_values,
            field_filter=args.field_filter,
            field_limit=args.field_limit,
            field_offset=args.field_offset,
        )


class ObjectStateFieldsCommandSpec(ObjectStateScopeQueryCommandSpec):
    capability = agent_capabilities.ui_get_object_state_fields

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        self.configure_scope_query_options(parser)
        parser.add_argument(
            "--contains",
            "--query",
            "--field-path-contains",
            "--path-contains",
            action="append",
            default=[],
            help="Case-insensitive field path substring; repeat to OR-match terms.",
        )
        parser.add_argument(
            "--field-path",
            "--path",
            dest="field_path",
            action="append",
            default=[],
            help="Exact ObjectState field path; repeat to inspect multiple fields.",
        )
        parser.add_argument(
            "--include-field-values",
            "--include-values",
            dest="include_field_values",
            action="store_true",
        )
        parser.add_argument(
            "--include-container-fields",
            action="store_true",
            help=(
                "Include parent dataclass/container fields when searching by "
                "--contains. Exact --field-path matches are always returned."
            ),
        )
        parser.add_argument("--field-limit", type=int, default=200)
        parser.add_argument("--max-fields", type=int, default=100)
        parser.add_argument("--max-value-items", type=int, default=20)
        parser.add_argument("--max-value-chars", type=int, default=1000)

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiObjectStateFieldListQuery:
        return UiObjectStateFieldListQuery.from_fields(
            scope_ids=self.resolved_scope_ids(args),
            field_paths=tuple(args.field_path),
            field_path_contains=tuple(args.contains),
            include_system_scopes=args.include_system_scopes,
            include_clean_fields=(
                UiObjectStateFieldFilter.named(args.field_filter) is AllFields
            ),
            include_container_fields=args.include_container_fields,
            field_filter=args.field_filter,
            include_field_values=args.include_field_values,
            field_limit=args.field_limit,
            field_offset=args.field_offset,
            max_fields=args.max_fields,
            max_value_items=args.max_value_items,
            max_value_chars=args.max_value_chars,
        )


class ObjectStateFieldHelpCommandSpec(ObjectStateFieldTargetCommandSpec):
    capability = agent_capabilities.ui_describe_object_state_field

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        self.configure_field_target_options(
            parser,
            scope_help=(
                "ObjectState scope id when two positional arguments are "
                "provided; otherwise treated as field_path."
            ),
            field_help="Dotted ObjectState field path.",
            scope_option_help="Optional scope id; omit when field path is unique.",
        )
        parser.add_argument("--max-description-chars", type=int, default=4_000)

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiObjectStateFieldHelpQuery:
        scope_id = args.scope_id_option or args.scope_id
        field_path = args.field_path_option or args.field_path
        if field_path is None and args.scope_id is not None:
            field_path = args.scope_id
            if args.scope_id_option is None:
                scope_id = None
        if not field_path:
            raise McpDevCliUsageError("object-state-field-help requires a field path.")
        return UiObjectStateFieldHelpQuery.from_fields(
            field_path=field_path,
            object_state_scope_id=scope_id,
            window_id=args.window_id,
            max_description_chars=args.max_description_chars,
        )


class ObjectStateSetCommandSpec(ObjectStateFieldTargetCommandSpec):
    capability = agent_capabilities.ui_mutate_object_state_field

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        self.configure_field_target_options(parser)
        parser.add_argument(
            "--value",
            help="JSON scalar/container value; non-JSON text is sent as a string.",
        )
        parser.add_argument(
            "--reset",
            action="store_true",
            help="Reset the field through ObjectState.reset_parameter.",
        )
        parser.add_argument("--request-token")
        parser.add_argument(
            "--no-field-values",
            dest="include_field_values",
            action="store_false",
            default=True,
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> UiObjectStateFieldMutationRequest:
        scope_id = args.scope_id_option or args.scope_id
        field_path = args.field_path_option or args.field_path
        if not scope_id:
            raise McpDevCliUsageError("object-state-set requires a scope id.")
        if not field_path:
            raise McpDevCliUsageError("object-state-set requires a field path.")
        if args.reset and args.value is not None:
            raise McpDevCliUsageError("--reset cannot be combined with --value.")
        if not args.reset and args.value is None:
            raise McpDevCliUsageError("object-state-set requires --value or --reset.")
        return UiObjectStateFieldMutationRequest.from_fields(
            object_state_scope_id=scope_id,
            field_path=field_path,
            value=(None if args.value is None else parse_cli_json_value(args.value)),
            reset=args.reset,
            window_id=args.window_id,
            include_field_values=args.include_field_values,
            request_token=args.request_token,
        )
