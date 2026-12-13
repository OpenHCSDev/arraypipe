"""Dataset and selected-dataset command declarations."""

from __future__ import annotations

import argparse

from arraypipe.agent.capability_declarations import agent_capabilities
from python_introspect import JsonValue
from arraypipe.agent.dto.dataset_inspection import (
    DatasetImageSampleRequest,
    DatasetPathInspectionRequest,
)
from arraypipe.mcp.dev_client_cli_options import McpToolArguments
from arraypipe.mcp.dev_client_cli_parsers import (
    add_request_field_option,
    request_field_bool_default,
)
from arraypipe.mcp.dev_client_commanding import SingleToolCommandSpec


class InspectDatasetCommandSpec(SingleToolCommandSpec):
    capability = agent_capabilities.inspect_dataset_path

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "dataset_path",
            help="Local dataset folder path under the configured agent read roots.",
        )
        add_request_field_option(
            parser,
            DatasetPathInspectionRequest,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            DatasetPathInspectionRequest,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        add_request_field_option(
            parser,
            DatasetPathInspectionRequest,
            "max_sample_files",
            "--max-sample-files",
        )
        add_request_field_option(
            parser,
            DatasetPathInspectionRequest,
            "max_component_values",
            "--max-component-values",
        )
        add_request_field_option(
            parser,
            DatasetPathInspectionRequest,
            "max_parse_failure_samples",
            "--max-parse-failure-samples",
        )
        add_request_field_option(
            parser,
            DatasetPathInspectionRequest,
            "max_files_to_parse",
            "--max-files-to-parse",
        )

    def tool_arguments(
        self,
        args: argparse.Namespace,
    ) -> dict[str, JsonValue]:
        request = DatasetPathInspectionRequest.from_fields(
            dataset_path=args.dataset_path,
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            max_sample_files=args.max_sample_files,
            max_component_values=args.max_component_values,
            max_parse_failure_samples=args.max_parse_failure_samples,
            max_files_to_parse=args.max_files_to_parse,
        )
        return McpToolArguments.from_payload(request.as_tool_arguments())


class SampleDatasetImageCommandSpec(SingleToolCommandSpec):
    capability = agent_capabilities.sample_dataset_image

    def configure_parser(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "dataset_path",
            help="Local dataset folder path under the configured agent read roots.",
        )
        parser.add_argument(
            "image_path",
            help="Virtual path, full virtual path, source path, or unique basename.",
        )
        add_request_field_option(
            parser,
            DatasetImageSampleRequest,
            "source_format",
            "--source-format",
            help="Dataset source format to use, or auto for handler detection.",
        )
        add_request_field_option(
            parser,
            DatasetImageSampleRequest,
            "pattern_format",
            "--pattern-format",
            help="Optional filename pattern format forwarded to the handler parser.",
        )
        add_request_field_option(parser, DatasetImageSampleRequest, "y", "--y")
        add_request_field_option(parser, DatasetImageSampleRequest, "x", "--x")
        add_request_field_option(
            parser,
            DatasetImageSampleRequest,
            "height",
            "--height",
        )
        add_request_field_option(parser, DatasetImageSampleRequest, "width", "--width")
        add_request_field_option(
            parser,
            DatasetImageSampleRequest,
            "resolution_index",
            "--resolution-index",
            help=(
                "Exact native resolution index (0 is full resolution). Omit for "
                "bounded automatic native-level selection."
            ),
        )
        add_request_field_option(
            parser,
            DatasetImageSampleRequest,
            "max_auto_resolution_size",
            "--max-auto-resolution-size",
            help="Largest spatial edge preferred during automatic level selection.",
        )
        add_request_field_option(
            parser,
            DatasetImageSampleRequest,
            "max_array_elements",
            "--max-array-elements",
            help="Largest sampled element count returned with pixel values.",
        )
        parser.add_argument(
            "--no-array-values",
            dest="no_array_values",
            action="store_true",
            default=not request_field_bool_default(
                DatasetImageSampleRequest,
                "include_array_values",
            ),
            help="Return image stats and sample bounds without sample pixel values.",
        )
        parser.add_argument(
            "--include-array-values",
            dest="no_array_values",
            action="store_false",
            default=not request_field_bool_default(
                DatasetImageSampleRequest,
                "include_array_values",
            ),
            help="Include sampled pixel values in the response.",
        )

    def tool_arguments(
        self,
        args: argparse.Namespace,
    ) -> dict[str, JsonValue]:
        request = DatasetImageSampleRequest.from_fields(
            dataset_path=args.dataset_path,
            image_path=args.image_path,
            source_format=args.source_format,
            pattern_format=args.pattern_format,
            y=args.y,
            x=args.x,
            height=args.height,
            width=args.width,
            resolution_index=args.resolution_index,
            max_auto_resolution_size=args.max_auto_resolution_size,
            include_array_values=not args.no_array_values,
            max_array_elements=args.max_array_elements,
        )
        return McpToolArguments.from_payload(request.as_tool_arguments())
