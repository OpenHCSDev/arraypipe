"""Input-stack resolution and source-binding loading for pattern groups."""

from __future__ import annotations

from arraypipe.source.source_binding_payload import apply_loaded_payload

from arraypipe.payload.runtime_source_binding_cache import RuntimeSourceBindingContextCache

from arraypipe.payload.runtime_stack_cache import RuntimeImageStackCache

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from arraypipe.payload.aligned_image_contexts import ImagePayloadStackComposition
from arraypipe.payload.runtime_image_loading import ImagePayloadSourceMetadataContext
from arraypipe.payload.runtime_image_values import ImagePayload
from arraypipe.payload.runtime_profile import RuntimeProfileLogger
from arraypipe.util.vfs_protocol import FileManagerLike
from arraypipe.source.source_binding_candidate_matcher import SourceBindingCandidateMatcher
from arraypipe.source.source_binding_matched_image_set import SourceBindingMatchedImageSet
from arraypipe.dataset_sources.source_bindings import SOURCE_BINDING_ALIAS_METADATA_FIELD
from arraypipe.source.source_image_identity import (
    SourceComponentMetadata,
    SourceImageIdentity,
)
from arraypipe.source.source_pattern_resolution import SourcePatternResolutionContext
from arraypipe.source.source_universe_requests import (
    SourceFileUniverse,
    SourceUniverseRequest,
)
from arraypipe.source.source_workspace_projection import VirtualWorkspaceSourceProjection
from arraypipe.source.source_workspace_projection_cache import WorkspaceSourceProjections
from arraypipe.dataset_sources.workspace_path_lookup import VirtualWorkspacePathLookup
from arraypipe.array_steps.function_core_executor import PatternGroupLoadRequest
from arraypipe.array_steps.function_output_manifest import (
    NoStepOutputManifestMatch,
    ProducedOutputSemantics,
    ProducedPathRecordIndex,
    step_output_manifest,
)
from arraypipe.array_steps.function_runtime import JsonValue

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternGroupInputLoadingMixin(PatternGroupLoadRequest):
    """Source-path matching, stack loading, and source-binding payload decoration."""

    pattern_group_info: JsonValue
    component_count: int

    @property
    def pattern_repr(self) -> str:
        return str(self.pattern_group_info)[:100]

    def _source_workspace_projection_authority(
        self,
    ) -> WorkspaceSourceProjections:
        return WorkspaceSourceProjections.for_context(self.context)

    @staticmethod
    def _is_relative_to(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
        except ValueError:
            return False
        return True

    @classmethod
    def _input_memory_path(cls, input_dir: Path, matched_path: str) -> str:
        """Return the VFS memory path for one matched source path."""
        path = Path(matched_path)
        if path.is_absolute() or cls._is_relative_to(path, input_dir):
            return str(path)
        return str(input_dir / path)

    @classmethod
    def _input_relative_path(cls, input_dir: Path, matched_path: str) -> Path:
        """Return matched path identity relative to the step input root."""
        path = Path(matched_path)
        if cls._is_relative_to(path, input_dir):
            return path.relative_to(input_dir)
        if path.is_absolute():
            return Path(path.name)
        return path

    def _resolve_matching_files(
        self,
    ) -> tuple[
        list[str],
        tuple[str, ...],
        VirtualWorkspaceSourceProjection | None,
        ProducedPathRecordIndex | None,
        tuple[ProducedOutputSemantics, ...] | None,
    ]:
        context = self.context
        plan = self.execution_plan
        source_handler = context.require_source_handler()
        output_manifest = step_output_manifest(context, plan)
        producer_index = output_manifest.producer_record_index(
            source_handler.parser,
        )
        producer_records = (
            None if producer_index is None
            else producer_index.matching_records(str(self.pattern_group_info))
        )
        producer_matching_files = (
            () if producer_records is None
            else tuple(record.output_path for record in producer_records)
        )
        matching_files = list(producer_matching_files)
        source_projection = (
            self._source_workspace_projection_authority().projection_if_available()
        )
        if not matching_files:
            read_backend = plan.read_backend
            if not read_backend:
                raise ValueError(
                    f"Compiled plan for step {plan.step_index} ({plan.step_name}) "
                    "has no read_backend."
                )
            matching_files = source_handler.path_list_from_pattern(
                str(plan.input_dir),
                self.pattern_group_info,
                context.filemanager,
                read_backend,
                list(plan.variable_components) if plan.variable_components else None,
                pattern_cache=context.runtime_pattern_discovery_cache,
            )
        if producer_index is not None and not producer_matching_files:
            selected_paths = [
                path for path in matching_files if producer_index.contains(path)
            ]
            if matching_files and not selected_paths:
                raise NoStepOutputManifestMatch
            matching_files = selected_paths
        if producer_index is not None:
            producer_records = producer_index.source_binding_members(
                matching_files,
                source_bindings=self.main_flow_source_binding_plan,
                identity_policy=context.source_image_set_identity_policy,
                parser=source_handler.parser,
            )
            matching_files = [record.output_path for record in producer_records]
            producer_matching_files = tuple(matching_files)
        if not matching_files:
            raise ValueError(
                f"No matching files found for pattern group {self.pattern_repr} "
                f"in {plan.input_dir}. "
                f"This indicates either: (1) no image files exist in the directory, "
                f"(2) files don't match the pattern, or (3) pattern parsing failed. "
                f"Check that input files exist and match the expected naming convention."
            )
        matching_files = self._filter_matching_files_for_group(matching_files)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Pattern %s matched %d files: %s",
                self.pattern_repr, len(matching_files),
                [Path(f).name for f in matching_files],
            )
        if not producer_matching_files:
            matching_files.sort()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Pattern %s sorted files: %s",
                self.pattern_repr,
                [Path(f).name for f in matching_files],
            )
        matching_files = self._filter_matching_files_for_source_bindings(matching_files)
        return matching_files, producer_matching_files, source_projection, producer_index, producer_records

    def load_input_stack(
        self,
    ) -> tuple[list[str], ImagePayload]:
        context = self.context
        plan = self.execution_plan
        input_dir = plan.require_input_dir()
        input_memory_type = plan.require_input_memory_type()
        matching_files, producer_matching_files, source_projection, producer_index, producer_records = (
            self._resolve_matching_files()
        )

        full_file_paths = [
            self._input_memory_path(input_dir, file_path)
            for file_path in matching_files
        ]
        workspace_path_lookups = tuple(
            VirtualWorkspacePathLookup.from_paths(
                virtual_path,
                full_virtual_path,
            )
            for virtual_path, full_virtual_path in zip(
                matching_files,
                full_file_paths,
                strict=True,
            )
        )
        workspace_source_lookups = (
            self._workspace_source_binding_lookups(
                source_projection,
                workspace_path_lookups,
            )
            if source_projection is not None
            else ()
        )
        if producer_index is not None:
            if producer_matching_files and producer_records is not None:
                producer_index.validate_input_records(producer_records)
            else:
                producer_records = producer_index.records_for_paths(matching_files)
        ImagePayloadStackComposition.validate_main_flow_cohort(producer_records)
        cached_stack = RuntimeImageStackCache.for_context(context).get(
            tuple(full_file_paths),
            memory_type=input_memory_type,
        )
        RuntimeProfileLogger.log(
            logger,
            "runtime_stack_cache_get",
            0.0,
            step=plan.step_index,
            step_name=plan.step_name,
            hit=cached_stack is not None,
            paths=len(full_file_paths),
            memory_type=input_memory_type,
        )
        if cached_stack is None:
            raw_slices = SourceFileUniverse(
                tuple(full_file_paths),
                (
                    plan.main_input_dependency.handle_load_input_stack(plan)
                ),
            ).load_images(context.filemanager, zarr_config=plan.zarr_config)
            if source_projection is not None:
                raw_slices = self._apply_projected_source_image_loading_semantics(
                    raw_slices,
                    workspace_path_lookups,
                    workspace_source_lookups,
                    source_projection,
                )
            elif not producer_matching_files:
                raw_slices = self._apply_unprojected_source_image_loading_semantics(
                    raw_slices,
                    workspace_path_lookups,
                )

            if not raw_slices:
                raise ValueError(
                    f"No valid images loaded for pattern group {self.pattern_repr} "
                    f"in {plan.input_dir}. "
                    f"Found {len(matching_files)} matching files but failed to load any valid images. "
                    f"This indicates corrupted image files, unsupported formats, or I/O errors. "
                    f"Check file integrity and format compatibility."
                )

            source_composition_mode = (
                source_projection.payload_composition_mode(workspace_source_lookups)
                if source_projection is not None and workspace_source_lookups
                else None
            )
            main_data_stack = ImagePayload.of(
                ImagePayloadStackComposition.from_loaded_images(
                    raw_slices,
                    producer_records=producer_records,
                    execution_plan=plan,
                    source_composition_mode=source_composition_mode,
                )
            )
            if not producer_records:
                metadata = main_data_stack.metadata
                domain = self.source_binding_plan.source_spatial_domain.with_source_cohort(
                    metadata.source_spatial_domain,
                    depth=len(matching_files),
                )
                main_data_stack = metadata.replace_fields(
                    source_spatial_domain=domain,
                ).attach_to(main_data_stack)
        else:
            main_data_stack = ImagePayload.of(cached_stack)

        return matching_files, main_data_stack

    def _workspace_source_binding_lookups(
        self,
        source_projection: VirtualWorkspaceSourceProjection,
        lookups: Sequence[VirtualWorkspacePathLookup],
    ) -> tuple[VirtualWorkspacePathLookup, ...]:
        """Return workspace paths owned by this step's exact source bindings."""

        bindings = self.source_binding_plan.binding_declarations
        return tuple(
            lookup
            for lookup in lookups
            for projection in (source_projection.for_lookup(lookup).source_projection(),)
            if projection is not None
            and any(projection.matches_binding(binding) for binding in bindings)
        )

    def _filter_matching_files_for_group(
        self,
        matching_files: list[str],
    ) -> list[str]:
        """Constrain grouped executions to files from the current component."""
        return self.execution_plan.main_input_dependency.handle_filter_matching_files_for_group(matching_files, self)

    def _filter_matching_files_for_source_bindings(
        self,
        matching_files: list[str],
    ) -> list[str]:
        """Constrain the loaded main stack to declared image source bindings."""

        return self.execution_plan.main_input_dependency.handle_filter_matching_files_for_source_bindings(matching_files, self, SourceBindingCandidateMatcher, SourceBindingMatchedImageSet)

    def _source_binding_load_universe(self) -> tuple[str, ...]:
        """Return loadable files available for source image-set expansion."""
        request = SourceUniverseRequest.from_context(
            context=self.context,
            plan=self.execution_plan,
            matching_files=(),
            source_projection=self._source_workspace_projection_authority().projection_if_available(
                axis_id=self.execution_plan.axis_id,
            ),
        )
        return request.runtime_universe_state().require_load_universe().files

    def _source_binding_candidate_context(self) -> SourcePatternResolutionContext:
        projection = self._source_workspace_projection_authority().projection_or_empty(
            axis_id=self.execution_plan.axis_id,
        )
        return RuntimeSourceBindingContextCache.for_context(self.context).source_pattern_context(
            parser=self.context.require_source_handler().parser,
            projection=projection,
            metadata_rules=self.source_binding_plan.metadata_rules,
        )

    def _apply_projected_source_image_loading_semantics(
        self,
        raw_slices: Sequence[ImagePayload],
        workspace_path_lookups: Sequence[VirtualWorkspacePathLookup],
        workspace_source_lookups: Sequence[VirtualWorkspacePathLookup],
        source_projection: VirtualWorkspaceSourceProjection,
    ) -> list[ImagePayload]:
        source_lookups = frozenset(workspace_source_lookups)
        return [
            self._apply_workspace_source_binding_payload(
                payload, source_projection=source_projection, lookup=lookup
            )
            if lookup in source_lookups
            else self._apply_workspace_source_payload(
                payload, source_projection=source_projection, lookup=lookup
            )
            for payload, lookup in zip(raw_slices, workspace_path_lookups, strict=True)
        ]

    def _apply_unprojected_source_image_loading_semantics(
        self,
        raw_slices: Sequence[ImagePayload],
        workspace_path_lookups: Sequence[VirtualWorkspacePathLookup],
    ) -> list[ImagePayload]:
        universe_state = SourceUniverseRequest.from_context(
            context=self.context,
            plan=self.execution_plan,
            matching_files=tuple(lookup.virtual_path for lookup in workspace_path_lookups),
            source_projection=None,
        ).runtime_universe_state()
        cache = RuntimeSourceBindingContextCache.for_context(self.context)
        source_metadata = cache.normalized_source_metadata(
            universe_state.source_metadata_by_path
        )
        source_context = SourcePatternResolutionContext.from_sources(
            parser=self.context.require_source_handler().require_parser(),
            source_paths_by_virtual_path={},
            source_metadata_by_path=source_metadata,
            metadata_rules=self.source_binding_plan.metadata_rules,
        )
        return [
            self._apply_source_binding_payload(
                payload,
                source_metadata=source_context.merged_metadata_for_paths(
                    (lookup.virtual_path, lookup.full_virtual_path)
                ),
                source_path=source_context.source_path_for(lookup.full_virtual_path),
                read_backend=self.execution_plan.read_backend,
            )
            for payload, lookup in zip(raw_slices, workspace_path_lookups, strict=True)
        ]

    def _apply_workspace_source_payload(
        self,
        payload: ImagePayload,
        *,
        source_projection: VirtualWorkspaceSourceProjection,
        lookup: VirtualWorkspacePathLookup,
    ) -> ImagePayload:
        """Attach workspace-owned source identity without requiring a binding."""

        entry = source_projection.for_lookup(lookup)
        source_ref = entry.source_ref()
        if source_ref is None:
            return payload
        source_context = ImagePayloadSourceMetadataContext(
            SourceImageIdentity(
                lookup.full_virtual_path,
                entry.source_metadata(),
            ),
            source_ref.backend,
            cast(FileManagerLike, self.context.filemanager),
            source_ref.backend_address,
        )
        metadata = source_context.metadata(payload)
        return entry.project_unbound_payload(
            metadata.payload_with(
                payload.data,
                payload.mask,
            ),
        )

    def _apply_workspace_source_binding_payload(
        self,
        payload: ImagePayload,
        *,
        source_projection: VirtualWorkspaceSourceProjection,
        lookup: VirtualWorkspacePathLookup,
    ) -> ImagePayload:
        entry = source_projection.for_lookup(lookup)
        projection = entry.require_source_projection()
        payload = entry.project_payload(payload)
        return self._apply_source_binding_payload(
            payload,
            source_metadata=entry.source_metadata(),
            source_path=entry.logical_path(),
            source_address=projection.ref.backend_address,
            read_backend=projection.ref.backend,
        )

    def _apply_source_binding_payload(
        self,
        payload: ImagePayload,
        *,
        source_metadata: SourceComponentMetadata | None,
        source_path: str,
        source_address: str | None = None,
        read_backend: str | None,
    ) -> ImagePayload:
        source_context = ImagePayloadSourceMetadataContext(
            SourceImageIdentity(source_path, source_metadata),
            read_backend,
            cast(FileManagerLike, self.context.filemanager),
            source_address,
        )
        source_bindings = self.source_binding_plan
        if not source_bindings.binding_declarations:
            metadata = source_context.metadata(payload)
            return metadata.payload_with(
                payload.data,
                payload.mask,
            )
        alias = source_context.source_identity.metadata_value(
            SOURCE_BINDING_ALIAS_METADATA_FIELD,
        )
        if alias is None:
            raise ValueError(
                f"Source-bound payload {source_path!r} has no declared source alias."
            )
        binding = source_bindings.binding_for_alias(alias)
        if binding is None:
            raise ValueError(
                f"Source-bound payload {source_path!r} declares unknown alias "
                f"{alias!r}."
            )
        return apply_loaded_payload(binding, payload, source_context)
