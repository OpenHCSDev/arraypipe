from __future__ import annotations

import argparse

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.dataset_inspection import SelectedDatasetFileQueryTarget
from arraypipe.agent.dto.dataset_selected import (
    SelectedDatasetFileQueryRequest,
    SelectedDatasetFileStreamRequest,
    SelectedDatasetImageInspectionRequest,
    SelectedDatasetImageSampleRequest,
)
from arraypipe.dataset_sources.file_inventory import DatasetFileSelection
from arraypipe.mcp.dev_client_cli_parsers import (
    add_component_filter_option,
    add_request_field_option,
    component_filter_argument,
    request_field_bool_default,
)
from arraypipe.mcp.dev_client_commanding import UiRequestCommandSpec

from collections.abc import Sequence
from arraypipe.mcp.dev_client_cli_parsers import (
    request_field_parameter,
)
from arraypipe.mcp.dev_client_commanding import RequestCommandSpec
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRequest,
    DatasetFileStreamRequest,
)
from arraypipe.dataset_sources.file_inventory import (
    AllFileSelection,
)


def dataset_file_stream_kind_default(
    request_type: type,
    file_paths: Sequence[str],
) -> type[DatasetFileSelection]:
    """Resolve the CLI stream-kind default through the request DTO."""
    if file_paths:
        return AllFileSelection
    return request_field_parameter(request_type, "kind").default

class QueryDatasetFilesCommandSpec(RequestCommandSpec):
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

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> DatasetFileQueryRequest:
        return DatasetFileQueryRequest.from_fields(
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

def configure_dataset_file_stream_parser(
    parser: argparse.ArgumentParser,
    *,
    include_dataset_path: bool,
    include_selected_target: bool,
    include_viewer_connection_aliases: bool = False,
    request_type: type = DatasetFileStreamRequest,
) -> None:
    """Configure shared CLI options for dataset file streaming commands."""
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
    add_request_field_option(parser, request_type, "limit", "--limit")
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
    add_request_field_option(parser, request_type, "host", *viewer_host_options, dest="viewer_host")
    add_request_field_option(parser, request_type, "port", *viewer_port_options, dest="viewer_port")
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
    persistence.add_argument("--non-persistent", dest="persistent", action="store_false")
    parser.add_argument("--fresh-viewer", action="store_true")

class StreamDatasetFilesCommandSpec(RequestCommandSpec):
    capability = agent_capabilities.stream_dataset_files_to_viewer
    default_timeout_seconds = 60.0

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        configure_dataset_file_stream_parser(
            parser,
            include_dataset_path=True,
            include_selected_target=False,
            include_viewer_connection_aliases=True,
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> DatasetFileStreamRequest:
        return DatasetFileStreamRequest.from_fields(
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



class SelectedDatasetImagesCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_inspect_selected_dataset_images

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_option(
            parser,
            SelectedDatasetImageInspectionRequest,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageInspectionRequest,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageInspectionRequest,
            "target",
            "--target",
            choices=tuple(SelectedDatasetFileQueryTarget.__registry__),
            help="Dataset root to inspect from the selected dataset manager row.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageInspectionRequest,
            "max_sample_files",
            "--max-sample-files",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageInspectionRequest,
            "max_component_values",
            "--max-component-values",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageInspectionRequest,
            "max_parse_failure_samples",
            "--max-parse-failure-samples",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageInspectionRequest,
            "max_files_to_parse",
            "--max-files-to-parse",
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> SelectedDatasetImageInspectionRequest:
        return SelectedDatasetImageInspectionRequest.from_fields(
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            target=args.target,
            max_sample_files=args.max_sample_files,
            max_component_values=args.max_component_values,
            max_parse_failure_samples=args.max_parse_failure_samples,
            max_files_to_parse=args.max_files_to_parse,
        )


class SelectedDatasetFilesCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_query_selected_dataset_files

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "kind",
            "--kind",
            type=DatasetFileSelection.named,
            choices=DatasetFileSelection.members(),
            metavar=DatasetFileSelection.names(),
            help="File kind to return.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "target",
            "--target",
            choices=tuple(SelectedDatasetFileQueryTarget.__registry__),
            help="Dataset root to query from the selected dataset manager row.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "path_contains",
            "--path-contains",
        )
        add_component_filter_option(parser)
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "offset",
            "--offset",
        )
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "limit",
            "--limit",
        )
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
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
            SelectedDatasetFileQueryRequest,
            "max_preview_lines",
            "--max-preview-lines",
        )
        add_request_field_option(
            parser,
            SelectedDatasetFileQueryRequest,
            "max_preview_bytes",
            "--max-preview-bytes",
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> SelectedDatasetFileQueryRequest:
        return SelectedDatasetFileQueryRequest.from_fields(
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            kind=args.kind,
            target=args.target,
            path_contains=args.path_contains,
            component_filters=component_filter_argument(args),
            offset=args.offset,
            limit=args.limit,
            include_previews=args.include_previews,
            max_preview_lines=args.max_preview_lines,
            max_preview_bytes=args.max_preview_bytes,
        )


class SelectedDatasetSampleCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_sample_selected_dataset_image

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "image_path",
            nargs="?",
            help=(
                "Virtual path, full virtual path, source path, or unique basename. "
                "If omitted, the first listed virtual image is sampled."
            ),
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "target",
            "--target",
            choices=tuple(SelectedDatasetFileQueryTarget.__registry__),
            help="Dataset root to sample from the selected dataset manager row.",
        )
        add_request_field_option(parser, SelectedDatasetImageSampleRequest, "y", "--y")
        add_request_field_option(parser, SelectedDatasetImageSampleRequest, "x", "--x")
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "height",
            "--height",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "width",
            "--width",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "resolution_index",
            "--resolution-index",
            help=(
                "Exact native resolution index (0 is full resolution). Omit for "
                "bounded automatic native-level selection."
            ),
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "max_auto_resolution_size",
            "--max-auto-resolution-size",
            help="Largest spatial edge preferred during automatic level selection.",
        )
        add_request_field_option(
            parser,
            SelectedDatasetImageSampleRequest,
            "max_array_elements",
            "--max-array-elements",
            help="Largest sampled element count returned with pixel values.",
        )
        parser.add_argument(
            "--no-array-values",
            dest="no_array_values",
            action="store_true",
            default=not request_field_bool_default(
                SelectedDatasetImageSampleRequest,
                "include_array_values",
            ),
            help="Return image stats and sample bounds without sample pixel values.",
        )
        parser.add_argument(
            "--include-array-values",
            dest="no_array_values",
            action="store_false",
            default=not request_field_bool_default(
                SelectedDatasetImageSampleRequest,
                "include_array_values",
            ),
            help="Include sampled pixel values in the response.",
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> SelectedDatasetImageSampleRequest:
        return SelectedDatasetImageSampleRequest.from_fields(
            image_path=args.image_path,
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            target=args.target,
            y=args.y,
            x=args.x,
            height=args.height,
            width=args.width,
            resolution_index=args.resolution_index,
            max_auto_resolution_size=args.max_auto_resolution_size,
            include_array_values=not args.no_array_values,
            max_array_elements=args.max_array_elements,
        )


class SelectedDatasetStreamCommandSpec(UiRequestCommandSpec):
    capability = agent_capabilities.ui_stream_selected_dataset_files_to_viewer
    default_timeout_seconds = 60.0

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        configure_dataset_file_stream_parser(
            parser,
            include_dataset_path=False,
            include_selected_target=True,
            request_type=SelectedDatasetFileStreamRequest,
        )

    def build_request(
        self,
        args: argparse.Namespace,
    ) -> SelectedDatasetFileStreamRequest:
        return SelectedDatasetFileStreamRequest.from_fields(
            file_paths=list(args.file_paths),
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            kind=(
                args.kind
                if args.kind is not None
                else dataset_file_stream_kind_default(
                    SelectedDatasetFileStreamRequest,
                    args.file_paths,
                )
            ),
            target=args.target,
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
