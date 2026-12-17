"""Selected-dataset UI-bridge command declarations."""

from __future__ import annotations

import argparse

from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.dataset_selected import (
    SelectedDatasetFileQueryRequest,
    SelectedDatasetFileStreamRequest,
    SelectedDatasetImageInspectionRequest,
    SelectedDatasetImageSampleRequest,
)
from arraypipe.mcp.dev_client_commands.dataset import (
    DatasetFileQueryOptionsMixin,
    DatasetFileStreamOptionsMixin,
    DatasetImageSampleOptionsMixin,
    DatasetInspectionOptionsMixin,
    SelectedDatasetCommandSpec,
)


class SelectedDatasetImagesCommandSpec(
    DatasetInspectionOptionsMixin, SelectedDatasetCommandSpec
):
    capability = agent_capabilities.ui_inspect_selected_dataset_images
    request_type = SelectedDatasetImageInspectionRequest
    target_help = "Dataset root to inspect from the selected dataset manager row."


class SelectedDatasetFilesCommandSpec(
    DatasetFileQueryOptionsMixin, SelectedDatasetCommandSpec
):
    capability = agent_capabilities.ui_query_selected_dataset_files
    request_type = SelectedDatasetFileQueryRequest
    target_help = "Dataset root to query from the selected dataset manager row."


class SelectedDatasetSampleCommandSpec(
    DatasetImageSampleOptionsMixin, SelectedDatasetCommandSpec
):
    capability = agent_capabilities.ui_sample_selected_dataset_image
    request_type = SelectedDatasetImageSampleRequest
    target_help = "Dataset root to sample from the selected dataset manager row."

    def configure_leading_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "image_path",
            nargs="?",
            help=(
                "Virtual path, full virtual path, source path, or unique basename. "
                "If omitted, the first listed virtual image is sampled."
            ),
        )


class SelectedDatasetStreamCommandSpec(
    DatasetFileStreamOptionsMixin, SelectedDatasetCommandSpec
):
    capability = agent_capabilities.ui_stream_selected_dataset_files_to_viewer
    request_type = SelectedDatasetFileStreamRequest
    target_help = "Dataset root to stream from the selected dataset manager row."
