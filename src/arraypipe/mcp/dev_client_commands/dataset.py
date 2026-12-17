"""Dataset command bases and direct dataset-path command declarations."""

from __future__ import annotations

import argparse
import inspect
from typing import Any, ClassVar

from formbridge.contracts import AgentCliRequest

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.dataset_inspection import (
    DatasetFileQueryRequest,
    DatasetFileStreamRequest,
    DatasetImageSampleRequest,
    DatasetPathInspectionRequest,
    SelectedDatasetFileQueryTarget,
)
from arraypipe.dataset_sources.file_inventory import (
    AllFileSelection,
    DatasetFileSelection,
)
from arraypipe.mcp.dev_client_cli_parsers import (
    add_bool_flag_pair,
    add_component_filter_option,
    add_request_field_option,
    add_request_field_options,
    component_filter_argument,
    request_field_bool_default,
    request_field_parameter,
)
from arraypipe.mcp.dev_client_commanding import (
    RequestCommandSpec,
    UiRequestCommandSpec,
)


class DatasetCommandMixin:
    """Shared request-option projection for direct and selected-dataset commands."""

    request_type: ClassVar[type[AgentCliRequest]]

    def build_request(self, args: argparse.Namespace) -> AgentCliRequest:
        """Build the typed dataset request DTO from its declared ``from_fields`` signature."""
        parsed = vars(args)
        overrides = {
            **self.target_request_kwargs(args),
            **self.extra_request_kwargs(args),
        }
        kwargs = {
            name: overrides[name] if name in overrides else parsed[name]
            for name in inspect.signature(self.request_type.from_fields).parameters
            if name in overrides or name in parsed
        }
        return self.request_type.from_fields(**kwargs)

    def extra_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        del args
        return {}

    def configure_leading_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add command-specific positional arguments before source options."""

    def configure_target_option(self, parser: argparse.ArgumentParser) -> None:
        """Add any command-target option (overridden by selected-dataset commands)."""

    def configure_operation_options(self, parser: argparse.ArgumentParser) -> None:
        """Add command-specific options after source and target options."""

    def configure_dataset_options(self, parser: argparse.ArgumentParser) -> None:
        self.configure_leading_arguments(parser)
        add_request_field_option(
            parser,
            self.request_type,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            self.request_type,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        self.configure_target_option(parser)
        self.configure_operation_options(parser)

    def target_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        raise NotImplementedError


class DirectDatasetCommandSpec(DatasetCommandMixin, RequestCommandSpec):
    """Direct dataset-path command accepting a positional ``dataset_path``."""

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "dataset_path",
            help="Local dataset folder path under the configured agent read roots.",
        )
        self.configure_dataset_options(parser)

    def target_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {"dataset_path": args.dataset_path}


class SelectedDatasetCommandSpec(DatasetCommandMixin, UiRequestCommandSpec):
    """Live UI-bridge command operating on the selected dataset manager row."""

    target_help: ClassVar[str]

    def configure_target_option(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_option(
            parser,
            self.request_type,
            "target",
            "--target",
            choices=tuple(SelectedDatasetFileQueryTarget.__registry__),
            help=self.target_help,
        )

    def configure_request_parser(self, parser: argparse.ArgumentParser) -> None:
        self.configure_dataset_options(parser)

    def target_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {"target": args.target}


class DatasetInspectionOptionsMixin(DatasetCommandMixin):
    """Shared parser and request builder for dataset inspection commands."""

    def configure_operation_options(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_options(
            parser,
            self.request_type,
            "max_sample_files",
            "max_component_values",
            "max_parse_failure_samples",
            "max_files_to_parse",
        )


class DatasetFileQueryOptionsMixin(DatasetCommandMixin):
    """Shared parser and request builder for dataset file-query commands."""

    def configure_operation_options(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_option(
            parser,
            self.request_type,
            "kind",
            "--kind",
            type=DatasetFileSelection.named,
            choices=DatasetFileSelection.members(),
            metavar=DatasetFileSelection.names(),
            help="File kind to return.",
        )
        add_request_field_options(parser, self.request_type, "path_contains")
        add_component_filter_option(parser)
        add_request_field_options(parser, self.request_type, "offset", "limit")
        add_request_field_option(
            parser,
            self.request_type,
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
        add_request_field_options(
            parser, self.request_type, "max_preview_lines", "max_preview_bytes"
        )

    def extra_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {"component_filters": component_filter_argument(args)}


class DatasetImageSampleOptionsMixin(DatasetCommandMixin):
    """Shared parser and request builder for dataset image-sampling commands."""

    def configure_leading_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "image_path",
            help="Virtual path, full virtual path, source path, or unique basename.",
        )

    def configure_operation_options(self, parser: argparse.ArgumentParser) -> None:
        add_request_field_options(parser, self.request_type, "y", "x", "height", "width")
        add_request_field_option(
            parser,
            self.request_type,
            "resolution_index",
            "--resolution-index",
            help=(
                "Exact native resolution index (0 is full resolution). Omit for "
                "bounded automatic native-level selection."
            ),
        )
        add_request_field_option(
            parser,
            self.request_type,
            "max_auto_resolution_size",
            "--max-auto-resolution-size",
            help="Largest spatial edge preferred during automatic level selection.",
        )
        add_request_field_option(
            parser,
            self.request_type,
            "max_array_elements",
            "--max-array-elements",
            help="Largest sampled element count returned with pixel values.",
        )
        add_bool_flag_pair(
            parser,
            dest="no_array_values",
            true_flag="--no-array-values",
            false_flag="--include-array-values",
            default=not request_field_bool_default(
                self.request_type, "include_array_values"
            ),
            true_help="Return image stats and sample bounds without sample pixel values.",
            false_help="Include sampled pixel values in the response.",
        )

    def extra_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        return {"include_array_values": not args.no_array_values}


class DatasetFileStreamOptionsMixin(DatasetCommandMixin):
    """Shared parser and request builder for dataset file-streaming commands."""

    default_timeout_seconds = 60.0

    def viewer_connection_flag_sets(
        self,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        return (("--viewer-host",), ("--viewer-port",), ("--viewer-transport-mode",))

    def configure_leading_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "file_paths",
            nargs="*",
            help=(
                "Virtual image paths, source paths, result paths, or unique basenames. "
                "If omitted, a bounded query selects streamable records."
            ),
        )

    def configure_operation_options(self, parser: argparse.ArgumentParser) -> None:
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
        parser.add_argument("--path-contains")
        add_component_filter_option(parser)
        add_request_field_options(parser, self.request_type, "limit")
        add_request_field_option(
            parser,
            self.request_type,
            "viewer_config_key",
            "--viewer-config-key",
            help="Registered viewer streaming config key (empty selects the default viewer).",
        )
        host_flags, port_flags, transport_flags = self.viewer_connection_flag_sets()
        add_request_field_option(
            parser, self.request_type, "host", *host_flags, dest="viewer_host"
        )
        add_request_field_option(
            parser, self.request_type, "port", *port_flags, dest="viewer_port"
        )
        add_request_field_option(
            parser,
            self.request_type,
            "transport_mode",
            *transport_flags,
            dest="viewer_transport_mode",
        )
        persistence = parser.add_mutually_exclusive_group()
        add_request_field_option(
            persistence,
            self.request_type,
            "persistent",
            "--persistent",
            dest="persistent",
            action="store_true",
        )
        persistence.add_argument(
            "--non-persistent", dest="persistent", action="store_false"
        )
        parser.add_argument("--fresh-viewer", action="store_true")

    def extra_request_kwargs(self, args: argparse.Namespace) -> dict[str, Any]:
        kind = (
            args.kind
            if args.kind is not None
            else (
                AllFileSelection
                if args.file_paths
                else request_field_parameter(self.request_type, "kind").default
            )
        )
        return {
            "file_paths": list(args.file_paths),
            "kind": kind,
            "component_filters": component_filter_argument(args),
            "host": args.viewer_host,
            "port": args.viewer_port,
            "transport_mode": args.viewer_transport_mode,
        }


class InspectDatasetCommandSpec(DatasetInspectionOptionsMixin, DirectDatasetCommandSpec):
    capability = agent_capabilities.inspect_dataset_path
    request_type = DatasetPathInspectionRequest


class SampleDatasetImageCommandSpec(
    DatasetImageSampleOptionsMixin, DirectDatasetCommandSpec
):
    capability = agent_capabilities.sample_dataset_image
    request_type = DatasetImageSampleRequest


class QueryDatasetFilesCommandSpec(DatasetFileQueryOptionsMixin, DirectDatasetCommandSpec):
    capability = agent_capabilities.query_dataset_files
    request_type = DatasetFileQueryRequest


class StreamDatasetFilesCommandSpec(
    DatasetFileStreamOptionsMixin, DirectDatasetCommandSpec
):
    capability = agent_capabilities.stream_dataset_files_to_viewer
    request_type = DatasetFileStreamRequest

    def viewer_connection_flag_sets(
        self,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        return (
            ("--viewer-host", "--host"),
            ("--viewer-port", "--port"),
            ("--viewer-transport-mode", "--transport-mode"),
        )
