from __future__ import annotations

import argparse
from collections.abc import Sequence

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.mcp.dev_client_cli_options import McpToolArguments
from arraypipe.mcp.dev_client_cli_parsers import (
    add_component_filter_option,
    add_request_field_option,
    component_filter_argument,
    request_field_parameter,
)
from arraypipe.mcp.dev_client_commanding import SingleToolCommandSpec
from python_introspect import JsonValue

from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRequest,
    DatasetFileStreamRequest,
    SelectedDatasetFileQueryTarget,
)
from arraypipe.dataset_sources.file_inventory import (
    AllFileSelection,
    DatasetFileSelection,
)


def dataset_file_stream_kind_default(
    request_type: type,
    file_paths: Sequence[str],
) -> type[DatasetFileSelection]:
    """Resolve the CLI stream-kind default through the request DTO."""
    if file_paths:
        return AllFileSelection
    return request_field_parameter(request_type, "kind").default


class QueryDatasetFilesCommandSpec(SingleToolCommandSpec):
    capability = agent_capabilities.query_dataset_files

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "dataset_path",
            help="Local dataset folder path under the configured agent read roots.",
        )
        add_request_field_option(
            parser,
            DatasetFileQueryRequest,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            DatasetFileQueryRequest,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        add_request_field_option(
            parser,
            DatasetFileQueryRequest,
            "kind",
            "--kind",
            type=DatasetFileSelection.named,
            choices=DatasetFileSelection.members(),
            metavar=DatasetFileSelection.names(),
            help="File kind to return.",
        )
        add_request_field_option(
            parser,
            DatasetFileQueryRequest,
            "path_contains",
            "--path-contains",
        )
        add_component_filter_option(parser)
        add_request_field_option(parser, DatasetFileQueryRequest, "offset", "--offset")
        add_request_field_option(parser, DatasetFileQueryRequest, "limit", "--limit")
        add_request_field_option(
            parser,
            DatasetFileQueryRequest,
            "include_previews",
            "--include-previews",
            dest="include_previews",
            action="store_true",
            help="Include bounded previews for text-like result artifacts.",
        )
        parser.add_argument(
            "--no-previews",
            dest="include_previews",
            action="store_false",
            help="Do not include bounded previews for text-like result artifacts.",
        )
        add_request_field_option(
            parser,
            DatasetFileQueryRequest,
            "max_preview_lines",
            "--max-preview-lines",
        )
        add_request_field_option(
            parser,
            DatasetFileQueryRequest,
            "max_preview_bytes",
            "--max-preview-bytes",
        )

    def tool_arguments(
        self,
        args: argparse.Namespace,
    ) -> dict[str, JsonValue]:
        request = DatasetFileQueryRequest.from_fields(
            dataset_path=args.dataset_path,
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            kind=args.kind,
            path_contains=args.path_contains,
            component_filters=component_filter_argument(args),
            offset=args.offset,
            limit=args.limit,
            include_previews=args.include_previews,
            max_preview_lines=args.max_preview_lines,
            max_preview_bytes=args.max_preview_bytes,
        )
        return McpToolArguments.from_payload(request.as_tool_arguments())


class DatasetFileStreamCommandOptions:
    """Shared CLI options for dataset file streaming commands."""

    @staticmethod
    def configure_parser(
        parser: argparse.ArgumentParser,
        *,
        include_dataset_path: bool,
        include_selected_target: bool,
        include_viewer_connection_aliases: bool = False,
        request_type: type = DatasetFileStreamRequest,
    ) -> None:
        if include_dataset_path:
            parser.add_argument(
                "dataset_path",
                help="Local dataset folder path under the configured agent read roots.",
            )
        parser.add_argument(
            "file_paths",
            nargs="*",
            help=(
                "Virtual image paths, source paths, result paths, or unique basenames. "
                "If omitted, a bounded query selects streamable records."
            ),
        )
        add_request_field_option(
            parser,
            request_type,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            request_type,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        parser.add_argument(
            "--kind",
            type=DatasetFileSelection.named,
            choices=DatasetFileSelection.members(),
            metavar=DatasetFileSelection.names(),
            default=None,
            help=(
                "File kind to resolve. Defaults to all for explicit paths and image "
                "for query-based streaming."
            ),
        )
        if include_selected_target:
            add_request_field_option(
                parser,
                request_type,
                "target",
                "--target",
                choices=tuple(SelectedDatasetFileQueryTarget.__registry__),
                help="Dataset root to stream from the selected dataset manager row.",
            )
        parser.add_argument("--path-contains")
        add_component_filter_option(parser)
        add_request_field_option(
            parser,
            request_type,
            "limit",
            "--limit",
        )
        add_request_field_option(
            parser,
            request_type,
            "viewer_config_key",
            "--viewer-config-key",
            help="Registered viewer streaming config key (empty selects the default viewer).",
        )
        viewer_host_options = ["--viewer-host"]
        viewer_port_options = ["--viewer-port"]
        viewer_transport_options = ["--viewer-transport-mode"]
        if include_viewer_connection_aliases:
            viewer_host_options.append("--host")
            viewer_port_options.append("--port")
            viewer_transport_options.append("--transport-mode")
        add_request_field_option(
            parser,
            request_type,
            "host",
            *viewer_host_options,
            dest="viewer_host",
        )
        add_request_field_option(
            parser,
            request_type,
            "port",
            *viewer_port_options,
            dest="viewer_port",
        )
        add_request_field_option(
            parser,
            request_type,
            "transport_mode",
            *viewer_transport_options,
            dest="viewer_transport_mode",
        )
        persistence = parser.add_mutually_exclusive_group()
        add_request_field_option(
            persistence,
            request_type,
            "persistent",
            "--persistent",
            dest="persistent",
            action="store_true",
        )
        persistence.add_argument(
            "--non-persistent",
            dest="persistent",
            action="store_false",
        )
        parser.add_argument("--fresh-viewer", action="store_true")


class StreamDatasetFilesCommandSpec(SingleToolCommandSpec):
    capability = agent_capabilities.stream_dataset_files_to_viewer
    default_timeout_seconds = 60.0

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        DatasetFileStreamCommandOptions.configure_parser(
            parser,
            include_dataset_path=True,
            include_selected_target=False,
            include_viewer_connection_aliases=True,
        )

    def tool_arguments(
        self,
        args: argparse.Namespace,
    ) -> dict[str, JsonValue]:
        request = DatasetFileStreamRequest.from_fields(
            dataset_path=args.dataset_path,
            file_paths=list(args.file_paths),
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            kind=(
                args.kind
                if args.kind is not None
                else dataset_file_stream_kind_default(
                    DatasetFileStreamRequest,
                    args.file_paths,
                )
            ),
            path_contains=args.path_contains,
            component_filters=component_filter_argument(args),
            limit=args.limit,
            viewer_config_key=args.viewer_config_key,
            host=args.viewer_host,
            port=args.viewer_port,
            transport_mode=args.viewer_transport_mode,
            persistent=args.persistent,
            fresh_viewer=args.fresh_viewer,
        )
        return McpToolArguments.from_payload(request.as_tool_arguments())
