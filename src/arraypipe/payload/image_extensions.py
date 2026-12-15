"""Raster and TIFF image-extension constants."""

from __future__ import annotations

from typing import Set

_TIFF_IMAGE_EXTENSIONS: Set[str] = {".tif", ".tiff"}

_RASTER_IMAGE_EXTENSIONS: Set[str] = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
}

DEFAULT_IMAGE_EXTENSIONS: Set[str] = set(_TIFF_IMAGE_EXTENSIONS)

LOADABLE_IMAGE_EXTENSIONS: Set[str] = _TIFF_IMAGE_EXTENSIONS | _RASTER_IMAGE_EXTENSIONS

from arraypipe.dataset_sources.source import DatasetSource

DatasetSource.register_default_axis_file_extensions(LOADABLE_IMAGE_EXTENSIONS)
