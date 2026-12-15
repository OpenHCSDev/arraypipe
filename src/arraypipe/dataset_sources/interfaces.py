"""Kernel metadata-handler and metadata-artifact-provider contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Dict, Mapping, Optional, Union

from arraypipe.axes.axis_declarations import AxisFamily
from arraypipe.dataset_sources.metadata_component_values import (
    AnalysisResultDirectory,
    MetadataComponentValueSet,
)
from metaclass_registry import AutoRegisterMeta
from polystore.constants import Backend
from polystore.streaming.viewer_transport import ViewerMetadataHandlerABC


class MetadataArtifactProvider(ABC, metaclass=AutoRegisterMeta):
    """Metadata artifact a dataset's metadata handler can resolve."""

    __registry_key__ = "artifact_name"
    __skip_if_no_key__ = True

    artifact_name: ClassVar[str | None] = None
    description: ClassVar[str] = ""

    @classmethod
    def require_artifact_name(cls) -> str:
        artifact_name = cls.artifact_name
        if artifact_name is None:
            raise ValueError(f"{cls.__name__} must declare artifact_name.")
        return artifact_name

    @classmethod
    def registered_provider_types(cls) -> tuple[type[MetadataArtifactProvider], ...]:
        return tuple(cls.__registry__.values())

    @classmethod
    def provider_type_for_handler(
        cls,
        artifact_name: str,
        handler: MetadataHandler,
    ) -> type[MetadataArtifactProvider] | None:
        for provider_type in cls.registered_provider_types():
            if (
                provider_type.require_artifact_name() == artifact_name
                and provider_type.supports_handler(handler)
            ):
                return provider_type
        return None

    @classmethod
    def supports_handler(cls, handler: MetadataHandler) -> bool:
        """Return whether this provider can resolve artifacts for a handler."""
        del handler
        return True

    @abstractmethod
    def resolve(
        self,
        handler: MetadataHandler,
        dataset_root: Union[str, Path],
    ) -> object:
        """Return this metadata artifact for a plate."""


class MetadataHandler(ViewerMetadataHandlerABC):
    """
    Abstract base class for reading a dataset's metadata.

    All metadata methods require str or Path objects for file paths.

    Subclasses must return required metadata from their declared metadata source
    or raise an exception explaining why the contract cannot be satisfied.
    """

    def source_workspace_root(self) -> Path:
        """Return the storage anchor for this owner's workspace-relative addresses."""
        return Path(self.dataset_root)

    def source_workspace_metadata_document(
        self,
    ) -> Mapping[str, object] | None:
        """Return source-workspace metadata for handlers that own virtual mappings."""

        return None

    def source_dataset(
        self,
    ) -> SourcePlaneDataset | None:
        """Return exact store-emitted source planes when the metadata owner has them."""

        return None

    def physical_source_paths(
        self,
    ) -> tuple[Path, ...]:
        """Return physical source files for format-recognition diagnostics.

        A dataset that is not a set of image files exposes none.
        """

        return ()

    def source_diagnostics(
        self,
    ) -> tuple[Mapping[str, object], ...]:
        """Return structured source-level diagnostics owned by this handler."""

        return ()

    def can_resolve_metadata_artifact(self, artifact_name: str) -> bool:
        """Return whether this handler can provide a declared metadata artifact."""
        return (
            MetadataArtifactProvider.provider_type_for_handler(
                artifact_name,
                self,
            )
            is not None
        )

    def resolve_metadata_artifact(
        self,
        artifact_name: str,
        dataset_root: Union[str, Path],
    ) -> object:
        """Resolve a declared metadata artifact for this plate."""
        provider_type = MetadataArtifactProvider.provider_type_for_handler(
            artifact_name,
            self,
        )
        if provider_type is None:
            raise ValueError(f"No metadata artifact provider for {artifact_name!r}.")
        return provider_type().resolve(self, dataset_root)

    @abstractmethod
    def find_metadata_file(self) -> Path:
        """
        Find the metadata file for a plate.

        Args:
            dataset_root: Path to the plate folder (str or Path)

        Returns:
            Path to the metadata file

        Raises:
            TypeError: If dataset_root is not a valid path type
            FileNotFoundError: If no metadata file is found
        """

    @abstractmethod
    def component_value_set(
        self,
    ) -> MetadataComponentValueSet:
        """Return value labels for every declared axis."""


    def get_component_values(
        self,
        component_name: str,
    ) -> Optional[Dict[str, Optional[str]]]:
        """Project display values at the viewer's string-keyed boundary."""

        values = self.component_value_set()._component_values[
            AxisFamily.active().named(component_name)
        ]
        return None if values is None else dict(values)

    def analysis_result_directories(
        self,
    ) -> tuple[AnalysisResultDirectory, ...]:
        """Return analysis-result directories declared by this metadata source."""
        return ()

    def parse_metadata(
        self
    ) -> Dict[str, Dict[str, Optional[str]]]:
        """Serialize available nominal component metadata.

        Args:
            dataset_root: Path to the plate folder (str or Path)

        Returns:
            Dict mapping component names to their key→name mappings
            Example: {"band": {"1": "primary", "2": "auxiliary"}}
        """
        result = {}
        component_values = self.component_value_set()
        for component, values in component_values.component_values():
            if values:
                result[component.name] = dict(values)
        return result

    _workspace_metadata_handler_type: ClassVar[type[MetadataHandler] | None] = None

    @classmethod
    def register_workspace_metadata_handler_type(
        cls, handler_type: type[MetadataHandler]
    ) -> None:
        """Register the metadata handler class that reads OpenHCS workspace overlays."""
        MetadataHandler._workspace_metadata_handler_type = handler_type

    def workspace_metadata_handlers(
        self,
        filemanager,
        cached_workspace_handler: MetadataHandler | None,
    ) -> tuple[tuple[MetadataHandler, ...], MetadataHandler | None]:
        """Return active metadata handlers for ``dataset_root`` plus updated overlay cache."""
        handler_type = MetadataHandler._workspace_metadata_handler_type
        if handler_type is None:
            return (self,), cached_workspace_handler
        metadata_path = self.dataset_root / handler_type.METADATA_FILENAME
        if not filemanager.exists(str(metadata_path), Backend.DISK.value):
            return (self,), cached_workspace_handler
        workspace_handler = cached_workspace_handler
        if workspace_handler is None:
            workspace_handler = handler_type(filemanager)
        workspace_handler.invalidate_metadata_cache()
        return (self, workspace_handler), workspace_handler

    def handle_supports_handler(self) -> bool:
        """Dispatch behavior for supports_handler."""
        return False

    def handle_supports_handler_for_pixel_size_metadata_artifact_provider(self) -> bool:
        """Dispatch behavior for supports_handler."""
        return False

    def handle_grid_dimensions(self, dataset_root: Path) -> tuple[int, int] | None:
        """Dispatch behavior for _grid_dimensions."""
        del dataset_root
        return None

    def handle_pixel_size(self, dataset_root: Path) -> float | None:
        """Dispatch behavior for _pixel_size."""
        del dataset_root
        return None

    def list_image_files(self, *, all_subdirs: bool = False) -> tuple[str, ...]:
        """Image files owned by this metadata handler; empty for non-image datasets."""
        del all_subdirs
        return ()


