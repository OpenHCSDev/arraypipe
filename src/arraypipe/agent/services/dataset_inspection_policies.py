from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from arraypipe.config.pipeline_config import GlobalPipelineConfig, PathPlanningConfig
from arraypipe.dataset_sources.filename_parser import FilenameParser
from arraypipe.dataset_sources.source import (
    DatasetSource,
    PreparedWorkspaceSource,
)
from formbridge.contracts import AgentError, AgentWarning
from arraypipe.agent.dto.dataset_inspection_summary import (
    DatasetInspectionConfidence,
    DatasetInspectionParseSummary,
    DatasetInspectionStatus,
    DatasetInspectionWorkspacePreparation,
    DatasetWorkspacePreparationOperation,
)

from arraypipe.runtime.viewer.viewer_streaming_service import StreamingService
from polystore.filemanager import FileManager


class DatasetInspectionText:
    """Static user-facing text for dataset inspection issues and advice."""

    LOCAL_PATH_HINT = "Pass a dataset folder under the configured agent read roots."
    DIRECTORY_HINT = "The inspection target must be a local directory."
    HANDLER_HINT = "Check source_format or make sure dataset metadata is present."
    LISTING_HINT = "The selected handler could not list image files read-only."
    NO_IMAGES_HINT = (
        "Check that image files exist under the dataset root or selected source layout."
    )
    RESULT_FILES_AVAILABLE_HINT = (
        "This root has analysis result artifacts but no inspectable image "
        "inventory. Query result files, or inspect viewer payloads if the run "
        "streamed images."
    )
    PARSER_HINT = (
        "The selected handler has no filename parser available for read-only parsing."
    )
    PARSE_LIMIT_HINT = (
        "Increase max_files_to_parse if full filename coverage is needed."
    )
    LOW_PARSE_COVERAGE_HINT = (
        "This may be the wrong folder, source_format, or pattern_format. "
        "Inspect a more specific image folder or pass an explicit source_format."
    )
    RAW_WORKSPACE_PREPARATION_REASON = (
        "Raw source layouts usually need initialize_workspace before execution; "
        "this inspection did not mutate the dataset."
    )
    PREPARED_WORKSPACE_REASON = (
        "Prepared workspace metadata is already present; read-only inspection did not need "
        "workspace preparation."
    )


class DatasetInspectionFileManagerFactory:
    """Create the FileManager expected by dataset source handlers."""

    def create(self) -> FileManager:
        from polystore.base import ensure_storage_registry, storage_registry

        ensure_storage_registry()
        return FileManager(storage_registry)


@dataclass(frozen=True)
class DatasetHandlerContext:
    """Resolved local dataset directory, file manager, and source handler."""

    dataset_path: Path
    filemanager: FileManager
    handler: DatasetSource


@dataclass(frozen=True)
class DatasetInspectionContext(DatasetHandlerContext):
    """Resolved dataset IO context shared by inspection, sampling, and streaming."""

    parser: FilenameParser | None
    warnings: tuple[AgentWarning, ...] = ()

    @property
    def source_format(self) -> str:
        return self.handler.source_name

    def for_context_stream_files(self):
        """Handle context presence for DatasetStreamingService.stream_files."""
        return None if self.parser is None else type(self.parser).__name__

    def streaming_service(self) -> StreamingService:
        """Create a StreamingService bound to this resolved dataset context."""
        return StreamingService(
            filemanager=self.filemanager,
            source_handler=self.handler,
            dataset_path=self.dataset_path,
        )


@dataclass(frozen=True)
class DatasetInspectionParseCoverage:
    """Parsed filename coverage for confidence and agent-facing warnings."""

    attempted_file_count: int
    parsed_file_count: int

    LOW_COVERAGE_MIN_ATTEMPTED = 10
    LOW_COVERAGE_RATIO = 0.5

    @classmethod
    def from_summary(
        cls,
        summary: DatasetInspectionParseSummary,
    ) -> DatasetInspectionParseCoverage:
        return cls(
            attempted_file_count=summary.attempted_file_count,
            parsed_file_count=summary.parsed_file_count,
        )

    @property
    def ratio(self) -> float:
        if self.attempted_file_count <= 0:
            return 0.0
        return self.parsed_file_count / self.attempted_file_count

    @property
    def is_low(self) -> bool:
        return (
            self.attempted_file_count >= self.LOW_COVERAGE_MIN_ATTEMPTED
            and self.ratio < self.LOW_COVERAGE_RATIO
        )

    @property
    def percent(self) -> float:
        return self.ratio * 100.0


class DatasetInspectionStatusPolicy:
    """Derive status and confidence from inspection evidence."""

    def status(
        self,
        *,
        errors: tuple[AgentError, ...],
        warnings: tuple[AgentWarning, ...],
    ) -> DatasetInspectionStatus:
        if errors:
            return DatasetInspectionStatus.ERROR
        if warnings:
            return DatasetInspectionStatus.PARTIAL
        return DatasetInspectionStatus.OK

    def confidence(
        self,
        *,
        errors: tuple[AgentError, ...],
        image_file_count: int,
        parse_coverage: DatasetInspectionParseCoverage,
    ) -> DatasetInspectionConfidence:
        if errors:
            return DatasetInspectionConfidence.NONE
        if not image_file_count:
            return DatasetInspectionConfidence.LOW
        if parse_coverage.parsed_file_count <= 0:
            return DatasetInspectionConfidence.LOW
        if parse_coverage.is_low:
            return DatasetInspectionConfidence.LOW
        if parse_coverage.ratio < 1.0:
            return DatasetInspectionConfidence.MEDIUM
        return DatasetInspectionConfidence.HIGH


class DatasetInspectionWorkspacePreparationPolicy:
    """Describe mutating workspace preparation without performing it."""

    def for_source(
        self,
        source_format: str,
    ) -> DatasetInspectionWorkspacePreparation:

        if (
            source_format
            == PreparedWorkspaceSource.require_registered_source().source_name
        ):
            return DatasetInspectionWorkspacePreparation(
                read_only_inspection=True,
                required_before_execution=False,
                operation=DatasetWorkspacePreparationOperation.NONE,
                reason=DatasetInspectionText.PREPARED_WORKSPACE_REASON,
            )
        return DatasetInspectionWorkspacePreparation(
            read_only_inspection=True,
            required_before_execution=True,
            operation=DatasetWorkspacePreparationOperation.INITIALIZE_WORKSPACE,
            reason=DatasetInspectionText.RAW_WORKSPACE_PREPARATION_REASON,
        )


class DatasetInspectionPathPlanningConfigProvider:
    """Resolve the saved global path-planning config used for result discovery."""

    def path_planning_config(self) -> PathPlanningConfig:
        from objectstate import get_saved_global_config

        global_config = get_saved_global_config(GlobalPipelineConfig)
        if global_config is None:
            return PathPlanningConfig()
        return global_config.path_planning_config
