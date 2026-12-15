from __future__ import annotations

import json
import logging
from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from arraypipe.axes.axis_declarations import Axis, AxisFamily
from arraypipe.context.processing_context import ProcessingContext
from arraypipe.dataset_sources.image_metadata_interfaces import ImageMetadataHandler
from arraypipe.dataset_sources.source import DatasetSource
from arraypipe.dataset_sources.workspace_metadata_document import (
    SpatialMetadataGeometryFields,
    WorkspaceMetadata,
)
from arraypipe.io.virtual_workspace_metadata import AtomicMetadataWriter
from arraypipe.dataset_sources.workspace_metadata_config import get_metadata_path
from arraypipe.io.virtual_workspace_metadata_schema import FIELDS
from metaclass_registry import AutoRegisterMeta
from polystore.filemanager import FileManager


class WorkspaceMetadataBase(ABC, metaclass=AutoRegisterMeta):
    """Shared OpenHCS metadata reading and writing."""

    __registry_key__ = "__name__"
    __skip_if_no_key__ = True

    def __init__(self, filemanager: FileManager):
        self.filemanager = filemanager
        self.atomic_writer = AtomicMetadataWriter()
        self.logger = logging.getLogger(self.__class__.__module__)


@dataclass(frozen=True)
class WorkspaceMetadataGenerationRequest(SpatialMetadataGeometryFields):
    """Request for writing one OpenHCS metadata subdirectory."""

    context: ProcessingContext
    output_dir: str
    write_backend: str
    is_main: bool
    sub_dir: str
    results_dir: Optional[str] = None

    def for_request_extract_metadata_from_disk_state(self, context, handler: DatasetSource):
        """Handle request presence for WorkspaceMetadataGenerator._extract_metadata_from_disk_state."""
        if self.grid_dimensions is None:
            metadata_handler = handler.metadata_handler
            if not isinstance(metadata_handler, ImageMetadataHandler):
                raise TypeError(f'Expected ImageMetadataHandler, got {type(metadata_handler).__name__}')
            grid_dimensions = metadata_handler.at(context.input_dir).get_metadata_grid_dimensions()
            pixel_size = metadata_handler.at(context.input_dir).get_metadata_pixel_size()
        else:
            grid_dimensions = self.grid_dimensions
            pixel_size = self.pixel_size
        return (grid_dimensions, pixel_size)


class WorkspaceMetadataGenerator(WorkspaceMetadataBase):
    """
    Generator for OpenHCS metadata files.

    Handles creation of openhcs_metadata.json files for processed plates,
    extracting information from processing context and output directories.

    Design principle: Generate metadata that accurately reflects what exists on disk
    after processing, not what was originally intended or what the source contained.
    """

    def __init__(self, filemanager: FileManager):
        """
        Initialize the metadata generator.

        Args:
            filemanager: FileManager instance for file operations
        """
        super().__init__(filemanager)

    def create_metadata(
        self,
        context: ProcessingContext,
        output_dir: str,
        write_backend: str,
        is_main: bool = False,
        dataset_root: str = None,
        sub_dir: str = None,
        results_dir: str = None,
        skip_if_complete: bool = False,
        allow_none_override: bool = False,
        grid_dimensions: tuple[int, int] | None = None,
        pixel_size: float | None = None,
    ) -> None:
        """Create or update subdirectory-keyed OpenHCS metadata file.

        Args:
            skip_if_complete: If True, skip update if the record already has every axis's value labels
            allow_none_override: If True, None values override existing fields;
                               if False (default), None values are filtered out to preserve existing fields
        """
        dataset_root_path = Path(dataset_root)
        metadata_path = get_metadata_path(dataset_root_path)
        if (grid_dimensions is None) != (pixel_size is None):
            raise ValueError(
                "Explicit metadata generation requires both grid_dimensions "
                "and pixel_size."
            )

        # Check if metadata already complete (if requested)
        if skip_if_complete and metadata_path.exists():
            with open(metadata_path, "r") as f:
                existing = json.load(f)

            subdir_data = existing.get(FIELDS.SUBDIRECTORIES, {}).get(sub_dir, {})
            if all(
                field in subdir_data for field in WorkspaceMetadata.collection_fields()
            ):
                self.logger.debug(f"Metadata for {sub_dir} already complete, skipping")
                return

        # Extract metadata from current state
        current_metadata = self._extract_metadata_from_disk_state(
            WorkspaceMetadataGenerationRequest(
                context=context,
                output_dir=output_dir,
                write_backend=write_backend,
                is_main=is_main,
                sub_dir=sub_dir,
                results_dir=results_dir,
                grid_dimensions=grid_dimensions,
                pixel_size=pixel_size,
            )
        )
        metadata_dict = current_metadata.to_document()

        # Filter None values unless override allowed
        if not allow_none_override:
            metadata_dict = {k: v for k, v in metadata_dict.items() if v is not None}

        self.atomic_writer.merge_subdirectory_metadata(
            metadata_path, {sub_dir: metadata_dict}
        )

    def _extract_metadata_from_disk_state(
        self,
        request: WorkspaceMetadataGenerationRequest,
    ) -> WorkspaceMetadata:
        """Extract metadata reflecting current disk state after processing.

        CRITICAL: Extracts axis value labels
        by parsing actual filenames in output_dir, NOT from the original input metadata cache.
        This ensures metadata accurately reflects what was actually written, not what was in the input.

        For example, if processing filters to only channels 1-2, the metadata will show only those channels.
        """
        context = request.context
        handler = context.source_handler

        context.require_metadata_cache()

        actual_files = self.filemanager.list_image_files(
            request.output_dir,
            request.write_backend,
        )
        relative_files = [f"{request.sub_dir}/{Path(f).name}" for f in actual_files]

        # Calculate relative results directory path (relative to plate root)
        # Example: "images_results" for images subdirectory
        relative_results_dir = None
        if request.results_dir:
            results_path = Path(request.results_dir)
            relative_results_dir = (
                results_path.name
            )  # Just the directory name, not full path

        grid_dimensions, pixel_size = request.for_request_extract_metadata_from_disk_state(context, handler)

        # CRITICAL: Extract component metadata from actual output files by parsing filenames
        # This ensures metadata reflects what was actually written, not the original input
        component_metadata = self._extract_component_metadata_from_files(
            actual_files, handler.parser
        )

        # Merge extracted component keys with display names from original metadata cache
        # This preserves display names (e.g., "tl-20") while using actual output components
        merged_metadata = self._merge_component_metadata(
            component_metadata, context.require_metadata_cache()
        )

        return WorkspaceMetadata(
            source_handler_name=handler.source_name,
            source_filename_parser_name=handler.parser.__class__.__name__,
            grid_dimensions=grid_dimensions,
            pixel_size=pixel_size,
            image_files=relative_files,
            axis_value_labels=WorkspaceMetadata.labels_by_field(merged_metadata),
            available_backends={request.write_backend: True},
            workspace_mapping=None,  # Preserve existing - filtered out by create_metadata()
            main=request.is_main if request.is_main else None,
            results_dir=relative_results_dir,
        )

    def _extract_component_metadata_from_files(
        self, file_paths: list, parser
    ) -> Dict[type[Axis], Optional[Dict[str, Optional[str]]]]:
        """
        Extract component metadata by parsing actual filenames.

        Args:
            file_paths: List of image file paths (guaranteed properly formed)
            parser: FilenameParser instance

        Returns:
            Dict mapping each axis to its component metadata (key -> display_name)

        """
        result = {component: {} for component in AxisFamily.active().axes}

        for file_path in file_paths:
            filename = Path(file_path).name
            parsed = parser.parse_filename(filename)
            if parsed is None:
                continue

            # Extract each component from the parsed filename
            for component in AxisFamily.active().axes:
                parsed_value = parsed.value_for(component)
                if parsed_value is not None:
                    component_value = str(parsed_value)
                    # Store with None as display name (will be merged with original metadata display names)
                    if component_value not in result[component]:
                        result[component][component_value] = None

        # Convert empty dicts to None (no metadata for that component)
        return {
            component: metadata_dict if metadata_dict else None
            for component, metadata_dict in result.items()
        }

    def _merge_component_metadata(
        self,
        extracted: Dict[type[Axis], Optional[Dict[str, Optional[str]]]],
        cache: Mapping[type[Axis], Optional[Dict[str, Optional[str]]]],
    ) -> Dict[type[Axis], Optional[Dict[str, Optional[str]]]]:
        """
        Merge extracted component keys with display names from original metadata cache.

        For each component:
        - Use extracted keys (what actually exists in output)
        - Preserve display names from cache (e.g., "tl-20" for channel "1")
        - If no display name in cache, use None

        Args:
            extracted: Component metadata extracted from output filenames
            cache: Original metadata cache with display names

        Returns:
            Merged metadata with actual components and preserved display names
        """
        result = {}
        for component in AxisFamily.active().axes:
            extracted_dict = extracted.get(component)
            cache_dict = cache.get(component)

            if extracted_dict is None:
                result[component] = None
            else:
                # For each extracted key, get display name from cache if available
                merged = {}
                for key in extracted_dict.keys():
                    display_name = cache_dict.get(key) if cache_dict else None
                    merged[key] = display_name

                result[component] = merged if merged else None

        return result
