"""Shared path, handler, inventory, and summary base for dataset inspection."""

from __future__ import annotations


from formbridge.contracts import AgentWarning
from zmqruntime.startup import EndpointStartupPhase, EndpointStartupStatus

from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionIssueCode,
)
from arraypipe.agent.path_policy import AgentPathPolicyError
from arraypipe.agent.services.dataset_inspection_components import (
    _DATASET_METADATA_ERRORS,
    DatasetInspectionComponentMetadataAccess,
)
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetInspectionText,
)
from arraypipe.config.pipeline_config import PathPlanningConfig
from arraypipe.source.dataset_file_inventory import DatasetFileInventory
from arraypipe.dataset_sources.file_inventory import DatasetFileSelection
from arraypipe.source.image_inventory import DatasetImageInventory
from arraypipe.source.result_file_inventory import DatasetResultFileInventory
from dataclasses import dataclass
from python_introspect import JsonObject
from arraypipe.agent.services.dataset_inspection_components import (
    backend_names,
    DatasetInspectionComponentCollection,
)
from arraypipe.agent.services.dataset_inspection_policies import (
    DatasetHandlerContext,
)
from arraypipe.dataset_sources.file_inventory import DatasetFileKind
from arraypipe.dataset_sources.filename_parser import FilenameParser


@dataclass(frozen=True)
class DatasetSourceInspector(DatasetHandlerContext):
    """Inspect one resolved dataset source handler and accumulate inspection warnings."""

    path_config: PathPlanningConfig
    metadata_access: DatasetInspectionComponentMetadataAccess
    warnings: list[AgentWarning]

    def metadata_file_path(self) -> str | None:
        try:
            metadata_path = self.handler.metadata_handler.at(
                self.dataset_path
            ).find_metadata_file()
            return str(metadata_path)
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.METADATA_FILE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    def grid_dimensions(self) -> tuple[int, int] | None:
        try:
            return self.handler.metadata_handler.handle_grid_dimensions(
                self.dataset_path
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.GRID_DIMENSIONS_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    def pixel_size(self) -> float | None:
        try:
            return self.handler.metadata_handler.handle_pixel_size(self.dataset_path)
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.PIXEL_SIZE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return None

    def available_backends(self) -> tuple[str, ...]:
        try:
            return backend_names(
                self.handler.available_backends(self.dataset_path)
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.AVAILABLE_BACKENDS_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return ()

    def parser(self, *, warn: bool = True) -> FilenameParser | None:
        try:
            return self.handler.parser
        except _DATASET_METADATA_ERRORS as exc:
            if warn:
                self.warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.PARSER_UNAVAILABLE.value,
                        message=str(exc),
                        hint=DatasetInspectionText.PARSER_HINT,
                    )
                )
            return None

    def file_inventory(
        self,
        parser: FilenameParser | None,
        query_kind: type[DatasetFileSelection],
        *,
        warn_on_recovered_listing_failure: bool = False,
    ) -> DatasetFileInventory:
        EndpointStartupStatus(
            EndpointStartupPhase.PREPARING_CAPABILITIES,
            "Reading dataset file inventory and native metadata",
        ).publish()
        image_inventory = DatasetImageInventory.empty(self.dataset_path)
        if query_kind.admits(DatasetFileKind.IMAGE):
            image_inventory = self.image_inventory()
        result_inventory = DatasetResultFileInventory.empty(self.dataset_path)
        if query_kind.admits(DatasetFileKind.RESULT) or not image_inventory.records:
            found_results = self.result_file_inventory(
                parser,
                warn_on_recovered_listing_failure=warn_on_recovered_listing_failure,
            )
            if query_kind.admits(DatasetFileKind.RESULT):
                result_inventory = found_results
            elif found_results.records:
                self.warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.RESULT_FILES_AVAILABLE.value,
                        message=(
                            "No image records were discoverable, but "
                            f"{len(found_results.records)} analysis result "
                            "artifact(s) were found."
                        ),
                        hint=DatasetInspectionText.RESULT_FILES_AVAILABLE_HINT,
                    )
                )
        return DatasetFileInventory.from_inventories(image_inventory, result_inventory)

    def image_inventory(self) -> DatasetImageInventory:
        try:
            return DatasetImageInventory.from_read_only_handler(
                dataset_root=self.dataset_path,
                handler=self.handler,
                filemanager=self.filemanager,
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.IMAGE_FILE_LISTING_FAILED.value,
                    message=str(exc),
                    hint=DatasetInspectionText.LISTING_HINT,
                )
            )
            return DatasetImageInventory.empty(self.dataset_path)

    def result_file_inventory(
        self,
        parser: FilenameParser | None,
        *,
        warn_on_recovered_listing_failure: bool = True,
    ) -> DatasetResultFileInventory:
        try:
            return DatasetResultFileInventory.from_handler_and_configured_output_root(
                dataset_root=self.dataset_path,
                metadata_handler=self.handler.metadata_handler,
                parser=parser,
                path_config=self.path_config,
            )
        except _DATASET_METADATA_ERRORS as exc:
            output_inventory = DatasetResultFileInventory.from_configured_output_root(
                dataset_root=self.dataset_path,
                path_config=self.path_config,
                parser=parser,
            )
            if warn_on_recovered_listing_failure or not output_inventory.records:
                self.warnings.append(
                    AgentWarning(
                        code=DatasetInspectionIssueCode.RESULT_FILE_LISTING_FAILED.value,
                        message=str(exc),
                        hint=(
                            "The selected handler declared result directories that "
                            "could not be scanned read-only."
                        ),
                    )
                )
            return output_inventory

    def metadata_values(self) -> DatasetInspectionComponentCollection:
        try:
            return self.metadata_access.collect(
                self.handler.metadata_handler,
                self.dataset_path,
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=DatasetInspectionIssueCode.METADATA_FILE_UNAVAILABLE.value,
                    message=str(exc),
                )
            )
            return DatasetInspectionComponentCollection.empty()

    def source_diagnostics(self) -> tuple[JsonObject, ...]:
        """Read structured diagnostics through the metadata-handler owner."""
        try:
            return tuple(
                dict(diagnostic)
                for diagnostic in self.handler.metadata_handler.at(
                    self.dataset_path
                ).source_diagnostics()
            )
        except _DATASET_METADATA_ERRORS as exc:
            self.warnings.append(
                AgentWarning(
                    code=(
                        DatasetInspectionIssueCode.SOURCE_DIAGNOSTICS_UNAVAILABLE.value
                    ),
                    message=str(exc),
                )
            )
            return ()


_DATASET_INSPECTION_ERRORS: tuple[type[Exception], ...] = (
    AgentPathPolicyError,
    OSError,
    LookupError,
    ValueError,
    TypeError,
    RuntimeError,
)


