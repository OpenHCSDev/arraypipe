from __future__ import annotations

from arraypipe.context.processing_context import RuntimeDomainCache
from arraypipe.payload.runtime_array_values import RuntimeArrayData

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from arraypipe.artifacts.payloads import NO_MAIN_FLOW_OUTPUT
from arraypipe.axes.axis_declarations import AxisFamily, PartitionAxis
from arraypipe.axes.component_group_scope import RuntimeFixedComponentValues
from arraypipe.axes.component_set import ComponentSet
from arraypipe.payload.aligned_image_payload import ImagePayloadConsumption
from arraypipe.payload.aligned_image_contexts import ImagePayloadStackComposition
from arraypipe.payload.aligned_image_slice_context import AlignedImageSliceContext
from arraypipe.payload.runtime_image_values import ImagePayload, ImagePayloadMetadata
from arraypipe.payload.runtime_plane_projection import NoPlaneAxis
from arraypipe.payload.runtime_profile import RuntimeProfileLogger
from arraypipe.payload.runtime_slice_memory import unstack_runtime_slices
from arraypipe.payload.runtime_slice_projection import RuntimeSliceProjection
from arraypipe.dataset_sources.source_matching import source_component_metadata_value
from arraypipe.array_steps.function_core_executor import PatternGroupData
from arraypipe.array_steps.function_output_identity import (
    FunctionOutputIdentityCache,
    FunctionOutputIdentity,
    FunctionOutputPathRequest,
)
from arraypipe.array_steps.function_output_manifest import (
    NoStepOutputManifestMatch,
    ProducedOutputSemantics,
    step_output_manifest,
)
from polystore.constants import Backend
from arraypipe.util.vfs_protocol import FileManagerLike
from arraypipe.payload.runtime_image_loading import ImagePayloadSourceMetadataContext
from arraypipe.array_steps.function_runtime import JsonValue
from arraypipe.array_steps.function_core_executor import PatternGroupLoadRequest
from arraypipe.array_steps.function_output_manifest import ProducedPathRecordIndex
from arraypipe.payload.runtime_source_binding_cache import RuntimeSourceBindingContextCache
from arraypipe.dataset_sources.source_bindings import SOURCE_BINDING_ALIAS_METADATA_FIELD
from arraypipe.source.source_binding_candidate_matcher import SourceBindingCandidateMatcher
from arraypipe.source.source_binding_matched_image_set import SourceBindingMatchedImageSet
from arraypipe.source.source_image_identity import SourceComponentMetadata
from arraypipe.source.source_universe_requests import SourceFileUniverse
from arraypipe.source.source_image_identity import SourceImageIdentity
from arraypipe.source.source_pattern_resolution import SourcePatternResolutionContext
from arraypipe.source.source_universe_requests import SourceUniverseRequest
from arraypipe.dataset_sources.workspace_path_lookup import VirtualWorkspacePathLookup
from arraypipe.source.source_workspace_projection import VirtualWorkspaceSourceProjection
from arraypipe.source.source_workspace_projection_cache import WorkspaceSourceProjections
from arraypipe.source.source_binding_payload import apply_loaded_payload

@dataclass(frozen=True)
class RuntimeImageStackCacheKey:
    """Identity for a stack loaded from an ordered runtime path set."""

    paths: tuple[str, ...]
    memory_type: str

    @classmethod
    def from_paths(
        cls,
        paths: tuple[str, ...],
        *,
        memory_type: str,
    ) -> RuntimeImageStackCacheKey:
        if not paths:
            raise ValueError("Runtime image stack cache paths cannot be empty.")
        if not memory_type:
            raise ValueError("Runtime image stack cache memory_type cannot be empty.")
        return cls(tuple(str(path) for path in paths), str(memory_type))


@dataclass(slots=True)
class RuntimeImageStackCache(RuntimeDomainCache):
    """Processing-context-local cache for adjacent step stack reuse."""

    stacks: dict[RuntimeImageStackCacheKey, RuntimeArrayData] = field(
        default_factory=dict
    )

    def get(
        self,
        paths: tuple[str, ...],
        *,
        memory_type: str,
    ) -> RuntimeArrayData | None:
        """Return a cached stack for the exact ordered path and memory contract."""
        return self.stacks.get(
            RuntimeImageStackCacheKey.from_paths(paths, memory_type=memory_type)
        )

    def store(
        self,
        paths: tuple[str, ...],
        *,
        memory_type: str,
        stack: RuntimeArrayData,
    ) -> None:
        """Store a stack produced for a just-saved ordered path set."""
        self.stacks[
            RuntimeImageStackCacheKey.from_paths(paths, memory_type=memory_type)
        ] = stack

    def discard_paths(self, paths: tuple[str, ...]) -> None:
        """Discard cached stacks that include any of the supplied paths."""
        path_set = frozenset(str(path) for path in paths)
        if not path_set:
            return
        for key in tuple(self.stacks):
            if path_set.intersection(key.paths):
                del self.stacks[key]

    def clear(self) -> None:
        """Release all retained stack payloads at the execution boundary."""
        self.stacks.clear()


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ResolvedOutputSlice:
    payload: ImagePayload
    metadata: ImagePayloadMetadata
    path: str
    record: ProducedOutputSemantics


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternGroupExecutionRequest(PatternGroupLoadRequest):
    """All runtime data needed to process one pattern group."""

    pattern_group_info: JsonValue
    component_count: int
    def loaded_plane_count(
        self,
        matching_files: Sequence[str],
        payload: ImagePayload,
    ) -> int:
        """The source path roster declares the initial runtime plane count."""
        return payload.metadata.source_spatial_domain.intrinsic_plane_count(
            np.shape(payload.data),
            len(matching_files),
        )

    def loaded_fixed_component_values(
        self,
        payload: ImagePayload,
    ) -> RuntimeFixedComponentValues:
        """Capture the source-selected cohort's common fixed coordinates."""
        source_provenance = payload.metadata.source_provenance.with_common_scalar_identity_from_planes()
        common_source_metadata = source_provenance.source_component_metadata or {}
        variable_components = ComponentSet.of(
            self.execution_plan.variable_components or ()
        )
        execution_group_component = self.execution_plan.execution_group_scope.component
        fixed_components = tuple(
            component
            for component in AxisFamily.active().axes
            if not issubclass(component, PartitionAxis)
            and component is not execution_group_component
            and component not in variable_components
            and source_component_metadata_value(
                common_source_metadata,
                component,
            )
            is not None
        )
        return source_provenance.require_common_component_values(fixed_components)

    def passthrough_producer_records(
        self,
        matching_files: Sequence[str],
    ) -> tuple[ProducedOutputSemantics, ...] | None:
        """Resolve the physical source paths selected by this request."""
        return step_output_manifest(
            self.context, self.execution_plan
        ).producer_output_records_for_paths(
            matching_files,
            self.context.require_source_handler().parser,
        )

    def run(self) -> None:
        start_time = time.time() if logger.isEnabledFor(logging.DEBUG) else None
        plan = self.execution_plan
        logger.debug("Processing pattern %s for axis %s", self.pattern_repr, plan.axis_id)

        try:
            load_started_at = time.perf_counter()
            matching_files, main_data_stack = self.load_input_stack()
        except NoStepOutputManifestMatch:
            logger.debug(
                "Skipping stale pattern group %s for step %s (%s); no files "
                "belong to producer manifest.",
                self.pattern_repr,
                plan.step_index,
                plan.step_name,
            )
            return
        try:
            RuntimeProfileLogger.log(
                logger,
                "pattern_load_stack",
                time.perf_counter() - load_started_at,
                step=plan.step_index,
                step_name=plan.step_name,
                pattern=self.pattern_repr,
            )
            execute_started_at = time.perf_counter()
            loaded = PatternGroupData.from_loaded_group(
                self,
                matching_files,
                main_data_stack,
            )
            processed_stack = loaded.execute_chain()
            RuntimeProfileLogger.log(
                logger,
                "pattern_execute_chain",
                time.perf_counter() - execute_started_at,
                step=plan.step_index,
                step_name=plan.step_name,
                pattern=self.pattern_repr,
            )
            if processed_stack is NO_MAIN_FLOW_OUTPUT:
                self._record_main_flow_passthrough(loaded.matching_files)
                RuntimeProfileLogger.log(
                    logger,
                    "pattern_no_main_flow_output",
                    0.0,
                    step=plan.step_index,
                    step_name=plan.step_name,
                    pattern=self.pattern_repr,
                )
                logger.debug(
                    "Pattern group %s for step %s recorded artifacts without "
                    "publishing main-flow output.",
                    self.pattern_repr,
                    plan.step_name,
                )
                return
            if not plan.requires_main_flow_checkpoint(self.context.step_plans):
                return
            output_records = self._save_outputs(
                cast(ImagePayload, processed_stack),
                loaded.matching_files,
            )
            output_paths = [record.output_path for record in output_records]
            cleanup_started_at = time.perf_counter()
            self._cleanup_collapsed_domains(
                output_records,
                loaded.matching_files,
                output_paths,
            )
            step_output_manifest(self.context, plan).record_outputs(
                output_records,
                collapsed_input_domain=(
                    len(output_records) < len(loaded.matching_files)
                ),
            )
            RuntimeProfileLogger.log(
                logger,
                "pattern_cleanup",
                time.perf_counter() - cleanup_started_at,
                step=plan.step_index,
                step_name=plan.step_name,
                pattern=self.pattern_repr,
            )
            if start_time is not None and logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Finished pattern group %s in %.2fs.",
                    self.pattern_repr,
                    time.time() - start_time,
                )
        except Exception as e:
            logger.error(
                "Error processing pattern group %s: %s", self.pattern_repr, e,
                exc_info=True,
            )
            raise ValueError(
                f"Failed to process pattern group {self.pattern_repr}: {e}"
            ) from e

    def _record_main_flow_passthrough(self, matching_files: Sequence[str]) -> None:
        """Record existing main-flow anchors for artifact-only step outputs."""
        if not matching_files:
            return
        plan = self.execution_plan
        if not plan.requires_main_flow_checkpoint(self.context.step_plans):
            return
        parser = self.context.require_source_handler().parser
        manifest = step_output_manifest(self.context, plan)
        producer_records = self.passthrough_producer_records(matching_files)
        if producer_records is None:
            input_dir = plan.require_input_dir()
            records = tuple(
                ProducedOutputSemantics.from_existing_main_flow_path(
                    plan,
                    self._input_memory_path(input_dir, matching_file),
                    parser,
                )
                for matching_file in matching_files
            )
        else:
            records = tuple(record.passed_through(plan) for record in producer_records)
        manifest.record_outputs(records)

    def _producer_output_contexts(
        self,
        matching_files: Sequence[str],
    ) -> tuple[AlignedImageSliceContext, ...]:
        """Resolve exact producer contexts for the loaded main-flow paths."""

        return step_output_manifest(
            self.context, self.execution_plan
        ).producer_output_contexts_for_paths(
            matching_files,
            self.context.require_source_handler().parser,
        )

    def _project_output_slices(
        self,
        processed_stack: ImagePayload,
        matching_files: Sequence[str],
    ) -> tuple[tuple[ImagePayload, AlignedImageSliceContext | None], ...]:
        """Split the function's main output into its published slices."""
        if processed_stack.declares_whole_image_output:
            output_context = self._unwrapped_main_flow_output_context()
            if output_context is None and self._passes_producer_outputs_through(
                1, len(matching_files)
            ):
                output_context = self._producer_output_contexts(matching_files)[0]
            if output_context is None:
                output_context = AlignedImageSliceContext.anonymous_main_flow()
            return ((processed_stack, output_context),)
        unstack_started_at = time.perf_counter()
        projected = processed_stack.main_output_slices(
            lambda data: self._unstack_main_output(data, len(matching_files))
        )
        RuntimeProfileLogger.log(
            logger,
            "pattern_source_unstack",
            time.perf_counter() - unstack_started_at,
            step=self.execution_plan.step_index,
            step_name=self.execution_plan.step_name,
            slices=len(projected),
        )
        return processed_stack.attach_main_output_contexts(
            projected, self, matching_files
        )

    def _unstack_main_output(
        self, processed_data: Any, expected_count: int,
    ) -> tuple[Any, ...]:
        """Split undeclared main-output pixels along their leading runtime-slice axis."""
        try:
            return unstack_runtime_slices(
                processed_data,
                self.execution_plan.require_output_memory_type(),
                self.execution_plan.output_device,
                expected_count=expected_count,
            )
        except ValueError as exc:
            output_shape = np.shape(processed_data)
            logger.error("Function output is not a valid image stack.")
            logger.error("Output shape: %s", output_shape)
            logger.error("Output ndim: %s", np.ndim(processed_data))
            raise ValueError(
                "Main processing must result in an image stack shaped "
                f"(N, H, W) or (N, H, W, C), got "
                f"{output_shape}"
            ) from exc

    @staticmethod
    def _keep_output_identity(
        identity: FunctionOutputIdentity,
    ) -> FunctionOutputIdentity:
        return identity

    def _resolve_output_slice(
        self,
        index: int,
        img_slice: ImagePayload,
        output_context: AlignedImageSliceContext,
        *,
        matching_files: list[str],
        num_outputs: int,
        num_inputs: int,
        qualify_passthrough: Callable[
            [FunctionOutputIdentity], FunctionOutputIdentity
        ],
        processed_stack: ImagePayload,
    ) -> _ResolvedOutputSlice:
        context = self.context
        input_filename = matching_files[index] if index < len(matching_files) else None
        output_path_request = FunctionOutputPathRequest(
            parser=context.require_source_handler().require_parser(),
            output_dir=self.execution_plan.require_output_dir(),
            output_payload=img_slice,
            input_path=input_filename,
            variable_components=self.execution_plan.require_variable_components(),
            input_aligned_output=num_outputs == num_inputs,
            identity_cache=context.get_runtime_cache(FunctionOutputIdentityCache, lambda _ctx: FunctionOutputIdentityCache()),
        )
        try:
            output_identity = FunctionOutputIdentity.from_request(output_path_request)
        except ValueError as exc:
            if input_filename is None:
                raise ValueError(
                    f"Function returned {num_outputs} output slices but only "
                    f"{num_inputs} input files were available, and output slice "
                    f"{index} does not carry payload component identity."
                ) from exc
            raise
        passthrough_identity = qualify_passthrough(output_identity)
        output_identity = processed_stack.qualify_output_identity(
            output_identity, output_context, passthrough_identity
        )
        output_path_text = str(output_identity.path_for_request(output_path_request))
        img_slice = ImagePayload.of(output_context.contextualize_image_payload(img_slice))
        output_metadata = img_slice.metadata
        output_component_metadata = output_identity.component_metadata(
            output_metadata.source_provenance.source_component_metadata,
        )
        if output_metadata.source_provenance.source_component_metadata != output_component_metadata:
            output_metadata = output_metadata.with_source_component_metadata(
                output_component_metadata
            )
            img_slice = output_metadata.attach_to(img_slice)
        output_record = ProducedOutputSemantics.from_output(
            self.execution_plan,
            output_path_text,
            output_identity,
            output_context=output_context,
            image_metadata=output_metadata,
            main_flow_plane_axis=processed_stack.plane_axis_for_output_context(output_context),
        )
        return _ResolvedOutputSlice(
            payload=img_slice,
            metadata=output_metadata,
            path=output_path_text,
            record=output_record,
        )

    def _save_outputs(
        self,
        processed_stack: ImagePayload,
        matching_files: list[str],
    ) -> list[ProducedOutputSemantics]:
        context = self.context
        unstack_started_at = time.perf_counter()
        projected_outputs = self._project_output_slices(processed_stack, matching_files)
        plan = self.execution_plan
        output_memory_type = plan.require_output_memory_type()
        stack_payload = processed_stack.output_stack_copy(
            projected_outputs,
            memory_type=output_memory_type,
            device=plan.output_device,
        )
        RuntimeProfileLogger.log(
            logger,
            "pattern_validate_unstack",
            time.perf_counter() - unstack_started_at,
            step=plan.step_index,
            step_name=plan.step_name,
            pattern=self.pattern_repr,
        )
        output_contexts = tuple(
            (
                context
                if context is not None
                else AlignedImageSliceContext.anonymous_main_flow()
            )
            for _payload, context in projected_outputs
        )
        save_started_at = time.perf_counter()

        output_slices = tuple(payload for payload, _context in projected_outputs)
        num_outputs = len(output_slices)
        num_inputs = len(matching_files)
        passed_through_records = processed_stack.resolve_passed_through_records(
            self, matching_files, num_outputs
        )
        passed_through_qualifiers: tuple[
            Callable[[FunctionOutputIdentity], FunctionOutputIdentity], ...
        ] = (
            (self._keep_output_identity,) * num_outputs
            if passed_through_records is None
            else tuple(
                record.apply_filename_qualifier for record in passed_through_records
            )
        )

        if num_outputs < num_inputs:
            logger.debug(
                "Function returned %d images from %d inputs - likely "
                "flattening operation",
                num_outputs,
                num_inputs,
            )
        elif num_outputs > num_inputs:
            logger.debug(
                "Function returned %s output slices from %s positional input "
                "files; extra slices must carry payload component identity.",
                num_outputs,
                num_inputs,
            )

        output_payloads = []
        output_payload_metadata = []
        output_paths_batch = []
        output_records = []

        overwritten_output_paths: list[str] = []
        output_directory_exists = context.filemanager.exists(
            str(self.execution_plan.output_dir),
            Backend.MEMORY.value,
        )
        for i, img_slice in enumerate(output_slices):
            resolved = self._resolve_output_slice(
                i, img_slice, output_contexts[i],
                matching_files=matching_files,
                num_outputs=num_outputs,
                num_inputs=num_inputs,
                qualify_passthrough=passed_through_qualifiers[i],
                processed_stack=processed_stack,
            )
            if output_directory_exists and context.filemanager.exists(
                resolved.path, Backend.MEMORY.value,
            ):
                overwritten_output_paths.append(resolved.path)
            output_payloads.append(resolved.payload)
            output_payload_metadata.append(resolved.metadata)
            output_paths_batch.append(resolved.path)
            output_records.append(resolved.record)

        FunctionOutputIdentity.validate_output_paths(
            output_paths_batch,
            input_paths=matching_files,
            step_name=self.execution_plan.step_name,
            pattern_repr=self.pattern_repr,
            identities=output_records,
        )

        if overwritten_output_paths:
            for output_path_text in overwritten_output_paths:
                context.filemanager.delete(output_path_text, Backend.MEMORY.value)
            RuntimeImageStackCache.for_context(context).discard_paths(
                tuple(overwritten_output_paths)
            )

        context.filemanager.ensure_directory(
            str(self.execution_plan.output_dir),
            Backend.MEMORY.value,
        )
        context.filemanager.save_batch(
            output_payloads,
            list[str | Path](output_paths_batch),
            Backend.MEMORY.value,
        )
        if stack_payload is not None:
            stack_payload = ImagePayload.of(
                ImagePayloadStackComposition.with_saved_output_context(
                    stack_payload,
                    output_payloads,
                    output_payload_metadata,
                    single_output_plane_axis=(
                        processed_stack.plane_axis_for_output_context(output_contexts[0])
                        if len(output_payloads) == 1
                        else NoPlaneAxis
                    ),
                )
            )
            RuntimeImageStackCache.for_context(context).store(
                tuple(output_paths_batch),
                memory_type=output_memory_type,
                stack=stack_payload,
            )
            RuntimeProfileLogger.log(
                logger,
                "runtime_stack_cache_store",
                0.0,
                step=self.execution_plan.step_index,
                step_name=self.execution_plan.step_name,
                paths=len(output_paths_batch),
                memory_type=output_memory_type,
            )
        RuntimeProfileLogger.log(
            logger,
            "pattern_save_outputs",
            time.perf_counter() - save_started_at,
            step=plan.step_index,
            step_name=plan.step_name,
            pattern=self.pattern_repr,
        )
        return output_records

    def _cleanup_collapsed_domains(
        self,
        output_records: Sequence[ProducedOutputSemantics],
        matching_files: list[str],
        output_paths: Sequence[str],
    ) -> None:
        context = self.context
        num_outputs = len(output_records)
        num_inputs = len(matching_files)

        if num_outputs >= num_inputs:
            return

        if self.execution_plan.input_dir == self.execution_plan.output_dir:
            return

        retained_paths = {Path(path).as_posix() for path in output_paths}
        retained_paths.update(
            Path(record.output_path).as_posix()
            for record in step_output_manifest(
                context, self.execution_plan
            ).produced_records()
        )
        input_dir = self.execution_plan.require_input_dir()
        output_dir = self.execution_plan.require_output_dir()
        for j in range(num_outputs, num_inputs):
            unused_filename = matching_files[j]
            unused_relative_path = self._input_relative_path(
                input_dir,
                unused_filename,
            )
            unused_path = output_dir / unused_relative_path
            if unused_path.as_posix() in retained_paths:
                continue
            if context.filemanager.exists(
                str(unused_path),
                Backend.MEMORY.value,
            ):
                RuntimeImageStackCache.for_context(context).discard_paths((str(unused_path),))
                context.filemanager.delete(
                    str(unused_path),
                    Backend.MEMORY.value,
                )
                logger.debug(
                    "Deleted unused collapsed-domain file after reduced "
                    "output cardinality: %s",
                    unused_path,
                )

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


@dataclass(frozen=True, slots=True, kw_only=True)
class ArtifactPatternGroupExecutionRequest(PatternGroupExecutionRequest):
    """Admit exact canonical producer values into an independent cohort."""

    def load_input_stack(
        self,
    ) -> tuple[list[str], ImagePayload]:
        edges = self.execution_plan.stored_primary_input_edges_for_group(
            self.compiled_group,
            self.component_key,
        )
        if not edges:
            raise ValueError("Artifact cohort requires complete stored primary inputs.")
        payloads: list[ImagePayload] = []
        matching_files: list[str] = []
        for edge in edges:
            artifact_input = self.runtime_artifact_input(edge)
            records = artifact_input.records(self.context.runtime_value_store)
            source_payload = (
                edge.spec.artifact_type.source_image_payload_from_runtime_value(
                    artifact_input.composed_value(records),
                )
            )
            if source_payload is None:
                raise ValueError(
                    f"Artifact cohort source {edge.spec.ref()!r} has no image context."
                )
            payloads.append(
                source_payload.copied(
                    memory_type=self.execution_plan.input_memory_type,
                    device=self.execution_plan.input_device,
                )
            )
            matching_files.extend(record.location.path for record in records)
        main_data_stack = ImagePayloadConsumption.NATURAL.compose_image_payload(
            self.execution_plan.step_name,
            tuple(payloads),
        ).payload
        return matching_files, main_data_stack

    def loaded_plane_count(
        self,
        matching_files: Sequence[str],
        payload: ImagePayload,
    ) -> int:
        """Canonical payloads declare their runtime axis independently of paths."""
        count = RuntimeSliceProjection.slice_count_from_values((payload,))
        return 1 if count is None else count

    def loaded_fixed_component_values(
        self,
        payload: ImagePayload,
    ) -> RuntimeFixedComponentValues:
        """Retain exact producer coordinates admitted by typed discovery."""
        return self.fixed_component_values

    def passthrough_producer_records(
        self,
        matching_files: Sequence[str],
    ) -> tuple[ProducedOutputSemantics, ...]:
        """Preserve input transport independently of artifact context admission."""
        records = step_output_manifest(
            self.context, self.execution_plan
        ).producer_records()
        if records is None:
            raise ValueError("Artifact input passthrough requires producer lineage.")
        return records


def _process_single_pattern_group(request: PatternGroupExecutionRequest) -> None:
    """Process one image pattern group through its assigned callable pattern."""
    request.run()
