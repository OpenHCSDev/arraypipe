"""Image-dataset metadata handlers and physical-calibration artifact providers."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Tuple, Union

from arraypipe.dataset_sources.filename_parser import FilenameParser
from arraypipe.dataset_sources.interfaces import (
    MetadataArtifactProvider,
    MetadataHandler,
)
from arraypipe.dataset_sources.metadata_component_values import (
    list_relative_disk_image_files,
)
from arraypipe.dataset_sources.source_metadata import SourceMetadataValue
from arraypipe.dataset_sources.source_metadata_records import source_metadata_dict
from arraypipe.dataset_sources.source_voxel_spacing import SourceVoxelSpacing
from polystore.filemanager import FileManager


class GridDimensionsMetadataArtifactProvider(MetadataArtifactProvider):
    """Provide tile grid dimensions from dataset metadata."""

    artifact_name = "grid_dimensions"
    description = "Grid dimensions (num_rows, num_cols) for position generation."

    @classmethod
    def supports_handler(cls, handler: MetadataHandler) -> bool:
        return handler.handle_supports_handler()

    def resolve(
        self,
        handler: ImageMetadataHandler,
        dataset_root: Union[str, Path],
    ) -> tuple[int, int]:
        return handler.at(dataset_root).get_grid_dimensions()


class PixelSizeMetadataArtifactProvider(MetadataArtifactProvider):
    """Provide plate pixel size for physical-unit analysis backends."""

    artifact_name = "pixel_size"
    description = "Pixel size in micrometers per pixel for physical-unit analysis."

    @classmethod
    def supports_handler(cls, handler: MetadataHandler) -> bool:
        return handler.handle_supports_handler_for_pixel_size_metadata_artifact_provider()

    def resolve(
        self,
        handler: ImageMetadataHandler,
        dataset_root: Union[str, Path],
    ) -> float:
        return handler.at(dataset_root).get_pixel_size()


class ImageMetadataHandler(MetadataHandler):
    """Metadata of a dataset made of image files: grid layout, pixel calibration and files."""

    def physical_source_paths(
        self,
    ) -> tuple[Path, ...]:
        """Return physical source files for format-recognition diagnostics."""

        root = Path(self.dataset_root)
        return tuple(
            path if path.is_absolute() else root / path
            for value in self.get_image_files(all_subdirs=True)
            for path in (Path(value),)
        )

    @abstractmethod
    def get_grid_dimensions(self) -> Tuple[int, int]:
        """
        Get grid dimensions for stitching from metadata.

        Args:
            dataset_root: Path to the plate folder (str or Path)

        Returns:
            Tuple of (grid_size_x, grid_size_y)

        Raises:
            TypeError: If dataset_root is not a valid path type
            FileNotFoundError: If no metadata file is found
            ValueError: If grid dimensions cannot be determined
        """

    def get_metadata_grid_dimensions(self) -> list[int]:
        """Serialization view: an empty list preserves genuinely unknown layout.

        Grid-consuming artifacts must still use strict ``get_grid_dimensions``.
        Metadata presentation and ordinary output writing do not establish or
        require a rectangular acquisition layout.
        """
        return list(self.get_grid_dimensions())

    def get_metadata_pixel_size(self) -> float:
        """Numeric serialization view, including a format's legacy unit default.

        This is not a request for physical calibration. Formats carrying relative
        or anisotropic source coordinates can preserve their numeric compatibility
        view without supplying the physical scalar artifact.
        """
        return self.get_pixel_size()

    def source_voxel_spacing(self) -> SourceVoxelSpacing:
        """Project this acquisition's physical calibration into source coordinates."""

        pixel_size = self.get_pixel_size()
        return SourceVoxelSpacing((pixel_size, pixel_size))

    def source_metadata_by_path(
        self,
        parser: FilenameParser,
        source_paths: Iterable[str],
    ) -> dict[str, dict[str, SourceMetadataValue]]:
        """Publish parsed source identities with acquisition-owned calibration.

        The filename parser owns component interpretation; this metadata owner
        supplies physical coordinates. Explicit source spacing takes precedence.
        """

        acquisition_spacing = self.source_voxel_spacing()
        sources = {}
        for path in source_paths:
            parsed = parser.parse_filename(Path(path).name)
            if parsed is None:
                continue
            values = source_metadata_dict(parsed.wire_mapping())
            SourceVoxelSpacing.from_source_metadata(values).with_missing_from(
                acquisition_spacing
            ).merge_into(values, path=path)
            sources[path] = values
        return sources

    @abstractmethod
    def get_pixel_size(self) -> float:
        """
        Get the pixel size from metadata.

        Args:
            dataset_root: Path to the plate folder (str or Path)

        Returns:
            Pixel size in micrometers

        Raises:
            TypeError: If dataset_root is not a valid path type
            FileNotFoundError: If no metadata file is found
            ValueError: If pixel size cannot be determined
        """

    @abstractmethod
    def get_image_files(
        self, all_subdirs: bool = False
    ) -> list[str]:
        """
        Get image files exposed by this metadata handler.

        Subclasses list their format's files; the base class
        must not infer another source's workspace metadata layout.
        """

    def handle_supports_handler(self) -> bool:
        return True

    def handle_supports_handler_for_pixel_size_metadata_artifact_provider(self) -> bool:
        return True

    def handle_grid_dimensions(self, dataset_root: Path) -> tuple[int, int] | None:
        dims = self.at(dataset_root).get_grid_dimensions()
        return (int(dims[0]), int(dims[1]))

    def handle_pixel_size(self, dataset_root: Path) -> float | None:
        return float(self.at(dataset_root).get_pixel_size())

    def list_image_files(self, *, all_subdirs: bool = False) -> tuple[str, ...]:
        return tuple(
            str(image_file)
            for image_file in sorted(self.get_image_files(all_subdirs=all_subdirs))
        )




class GetPixelSizeMetadataHandler(ImageMetadataHandler):
    """Image metadata whose scalar pixel size derives from per-source voxel spacing."""

    @abstractmethod
    def _source_voxel_spacings(self) -> tuple[SourceVoxelSpacing, ...]:
        ...

    def source_voxel_spacing(self) -> SourceVoxelSpacing:
        return SourceVoxelSpacing.common(self._source_voxel_spacings())

    def get_pixel_size(self) -> float:
        return SourceVoxelSpacing.require_physical_pixel_size(
            self._source_voxel_spacings()
        )


class DiskImageFileListingMetadataHandler(ImageMetadataHandler):
    """Metadata handler mixin for formats whose images are disk files under the plate root."""

    filemanager: FileManager

    def get_image_files(
        self, all_subdirs: bool = False
    ) -> list[str]:
        return list_relative_disk_image_files(
            self.filemanager,
            self.dataset_root,
            recursive=True,
        )
