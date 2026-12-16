"""Materialization core (writer-based, greenfield).

Key idea: the abstraction boundary is the output *format* (writers), not per-analysis handlers.
"""
from __future__ import annotations

from arraypipe.artifacts.plans import ArtifactOutputPlan
from arraypipe.axes.axis_declarations import Axis
from arraypipe.context.processing_context import ExecutingContext
from arraypipe.materialization.backend_saver import PathHelper
from arraypipe.materialization.contracts import (
    _WRITERS_BY_OPTIONS,
    CandidatePathSelector,
    MaterializationContext,
    MaterializationSpec,
    OutputPathProjection,
    PrimaryPathSelector,
    WriterFunction,
    WriterSpec,
    materialization_emits_variable_component_planes,
)
from arraypipe.materialization.input_projections import (
    MaterializationInput,
    MaterializationInputItem,
)
from arraypipe.materialization.materialization_authorities import BackendKwargsAbsent, BackendKwargsInput, MaterializationBatch, normalize_backend_kwargs, normalize_backend_sequence, single_file_writer, validate_allowed_backends, validate_text_payload
from arraypipe.materialization.materialization_path_authorities import (
    image_file_candidate_paths,
    MaterializationCandidatePathAuthority,
    PrimaryPathAuthority,
    tiff_stack_candidate_paths,
    _format_image_sequence_index,
    _normalized_relative_materialization_path,
    _relative_materialization_output_path,
)
from arraypipe.materialization.options import (
    _NAMED_PATH_BACKREFERENCE,
    CsvOptions,
    FileBundleOptions,
    ImageFileOptions,
    JsonOptions,
    TabularExtractionOptions,
    TextOptions,
    TiffStackOptions,
)
from arraypipe.materialization.outputs import (
    MaterializationValue,
    Output,
    TabularRow,
    TabularRows,
    SLICE_INDEX_FIELD,
    build_tabular_rows,
    should_add_slice_index,
    TextOutput,
    Utf8TextOutput,
    tabular_rows_from_payload,
)
from arraypipe.materialization.source_stems import SourceStemAuthority
from arraypipe.materialization.tiff_stack_axis_projection import RuntimePlaneStackAxisMetadataProjection
from arraypipe.payload.image_file_serialization import ImageFileFormat
from arraypipe.payload.runtime_tabular_values import ColumnarRows
from arraypipe.source.source_image_identity import SourceImageIdentity
from arraypipe.dataset_sources.source_matching import source_metadata_value
from polystore.filemanager import FileManager


import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence, Sized
from dataclasses import replace
from functools import singledispatch
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from python_introspect import JsonValue, to_jsonable

import arraypipe.payload.numpy_jsonable  # noqa: F401  (numpy values in to_jsonable)
from dataclasses import is_dataclass
from arraypipe.materialization.csv_outputs import (
    _csv_header,
    _render_csv_rows,
    _render_csv_table,
)
from arraypipe.materialization.outputs import (
    tabular_row_from_payload,
)
from abc import abstractmethod
from dataclasses import dataclass, field
from arraypipe.materialization.tiff_stack_axis_projection import (
    RuntimePlaneStackAxesProjectionSelection,
)
from arraypipe.payload.runtime_image_values import ImagePayloadMetadata
from metaclass_registry.strategies import (
    AlwaysMatchesContextMixin,
    MostDerivedContextStrategyMixin,
)


def _tiff_stack_slice_path(
    paths: PathHelper,
    options: TiffStackOptions,
    *,
    index: int,
    slice_count: int,
) -> str:
    return paths.patterned_output_path(
        options.slice_pattern,
        index=index,
        preserve_single_source_output=slice_count == 1,
    )


class TiffStackSlicePayloadAuthority:
    """Own how TIFF stack materialization expands payloads into saved slices."""

    @staticmethod
    def slices(
        materialization_input: MaterializationInput,
    ) -> tuple[MaterializationValue, ...]:
        return materialization_input.slices()


@dataclass(frozen=True)
class TiffStackSliceMetadataRequest:
    """Input facts needed to align metadata to emitted TIFF slices."""

    materialization_input: MaterializationInput
    slice_count: int
    variable_components: Sequence[type[Axis]] = field(default_factory=tuple)
    artifact_source_identity: SourceImageIdentity | None = None

    @property
    def input_item_count(self) -> int:
        return len(self.materialization_input.items)

    @property
    def has_empty_slice_set(self) -> bool:
        return self.slice_count <= 0

    @property
    def has_presliced_payloads(self) -> bool:
        return self.input_item_count == self.slice_count

    @property
    def has_single_payload(self) -> bool:
        return self.input_item_count == 1

    @property
    def has_single_presliced_payload(self) -> bool:
        return self.has_single_payload and self.has_presliced_payloads


class TiffStackSliceMetadataPolicy(MostDerivedContextStrategyMixin[TiffStackSliceMetadataRequest]):
    """One cardinality policy for TIFF slice metadata projection."""

    @abstractmethod
    def metadata_for_slices(
        self,
        request: TiffStackSliceMetadataRequest,
    ) -> tuple[ImagePayloadMetadata, ...]:
        """Return one metadata record for each emitted TIFF slice."""


class UnknownTiffStackSliceMetadataPolicy(
    AlwaysMatchesContextMixin[TiffStackSliceMetadataRequest],
    TiffStackSliceMetadataPolicy,
):
    """Ambiguous cardinality gets empty metadata rather than invented identity."""

    strategy_key = "unknown"

    def metadata_for_slices(
        self,
        request: TiffStackSliceMetadataRequest,
    ) -> tuple[ImagePayloadMetadata, ...]:
        return tuple(ImagePayloadMetadata() for _index in range(request.slice_count))


class PreslicedTiffStackSliceMetadataPolicy(UnknownTiffStackSliceMetadataPolicy):
    """Input items already correspond one-to-one with emitted TIFF slices."""

    strategy_key = "presliced"

    def matches(self, request: TiffStackSliceMetadataRequest) -> bool:
        return request.has_presliced_payloads

    def metadata_for_slices(
        self,
        request: TiffStackSliceMetadataRequest,
    ) -> tuple[ImagePayloadMetadata, ...]:
        selected_variable_components = RuntimePlaneStackAxesProjectionSelection(
            variable_components=request.variable_components,
            artifact_source_identity=request.artifact_source_identity,
            items=request.materialization_input.items,
        ).axes()
        projector = RuntimePlaneStackAxisMetadataProjection(
            tuple(
                component
                for component in request.variable_components
                if component.name in selected_variable_components

            ),
            request.artifact_source_identity,
        )
        return tuple(
            projector.metadata_for_item(item)
            for item in request.materialization_input.items
        )


class SinglePayloadTiffStackSliceMetadataPolicy(UnknownTiffStackSliceMetadataPolicy):
    """One stacked payload is being split into emitted TIFF slices."""

    strategy_key = "single_payload"

    def matches(self, request: TiffStackSliceMetadataRequest) -> bool:
        return request.has_single_payload

    def metadata_for_slices(
        self,
        request: TiffStackSliceMetadataRequest,
    ) -> tuple[ImagePayloadMetadata, ...]:
        metadata = request.materialization_input.items[0].metadata
        return tuple(
            metadata.for_source_plane(index) for index in range(request.slice_count)
        )


class SinglePreslicedTiffStackSliceMetadataPolicy(
    PreslicedTiffStackSliceMetadataPolicy,
    SinglePayloadTiffStackSliceMetadataPolicy,
):
    """One input item already represents the one emitted TIFF slice."""

    strategy_key = "single_presliced"

    def matches(self, request: TiffStackSliceMetadataRequest) -> bool:
        return request.has_single_presliced_payload


class EmptyTiffStackSliceMetadataPolicy(
    PreslicedTiffStackSliceMetadataPolicy,
    SinglePayloadTiffStackSliceMetadataPolicy,
):
    """No emitted slices means no metadata records."""

    strategy_key = "empty"

    def matches(self, request: TiffStackSliceMetadataRequest) -> bool:
        return request.has_empty_slice_set

    def metadata_for_slices(
        self,
        request: TiffStackSliceMetadataRequest,
    ) -> tuple[ImagePayloadMetadata, ...]:
        return ()


class TiffStackSliceMetadataAuthority:
    """Owns metadata alignment for TIFF slices emitted from runtime payloads."""

    def metadata_for_slices(
        self,
        materialization_input: MaterializationInput,
        slice_count: int,
        *,
        variable_components: Sequence[type[Axis]] = (),
        artifact_source_identity: SourceImageIdentity | None = None,
    ) -> tuple[ImagePayloadMetadata, ...]:
        request = TiffStackSliceMetadataRequest(
            materialization_input=materialization_input,
            slice_count=slice_count,
            variable_components=tuple(variable_components),
            artifact_source_identity=artifact_source_identity,
        )
        policy = TiffStackSliceMetadataPolicy.for_context(
            request,
            error_subject="TIFF stack slice metadata",
        )
        return policy.metadata_for_slices(request)


_TIFF_STACK_SLICE_METADATA = TiffStackSliceMetadataAuthority()



def csv_render(data: MaterializationValue, options: CsvOptions) -> str:
    """Render data through the CSV format owner (public API replacing CsvOptions.render)."""
    rendered = options.render(data)
    return _render_csv(data, options) if rendered is None else rendered


def _render_csv(data: MaterializationValue, options: CsvOptions) -> str:
    if isinstance(data, pd.DataFrame):
        return data.set_axis(
            _csv_header(tuple(str(column) for column in data.columns)), axis=1
        ).to_csv(index=False)

    if direct_rows := _direct_csv_mapping_rows(data, options):
        rows, fieldnames = direct_rows
        return _render_csv_rows(rows, fieldnames)
    if direct_object_rows := _direct_csv_object_rows(data, options):
        rows, fieldnames = direct_object_rows
        return _render_csv_object_rows(rows, fieldnames)

    rows = build_tabular_rows(data, options)
    if rows.declared_fieldnames:
        return _render_csv_rows(rows, rows.declared_fieldnames)
    if not rows and options.fields:
        return _render_csv_rows((), tuple(options.fields))
    if not rows:
        return pd.DataFrame(rows).to_csv(index=False)
    return _render_csv_rows(rows, options.resolved_fieldnames(rows))


def _direct_csv_mapping_rows(
    data: MaterializationValue,
    options: CsvOptions,
) -> tuple[Sequence[Mapping], tuple[str, ...]] | None:
    """Return existing mapping rows when generic extraction would be a no-op."""
    rows = options.direct_rows_if_unextracted(data)
    if rows is None:
        return None
    if not rows:
        if options.fields:
            return rows, tuple(options.fields)
        return None
    first_row = rows[0]
    if not isinstance(first_row, Mapping):
        return None

    fieldnames = options.resolved_fieldnames(data)
    if (
        SLICE_INDEX_FIELD in fieldnames
        and SLICE_INDEX_FIELD not in first_row
    ):
        return None
    return data, fieldnames


def _direct_csv_object_rows(
    data: MaterializationValue,
    options: CsvOptions,
) -> tuple[Sequence, tuple[str, ...]] | None:
    """Return object rows when declared fields let us avoid dict materialization."""
    rows = options.direct_rows_if_unextracted(data)
    if rows is None or not options.has_fields():
        return None
    if not rows:
        return rows, tuple(options.fields)
    first_row = rows[0]
    if isinstance(first_row, Mapping):
        return None
    if not is_dataclass(first_row):
        return None
    return data, tuple(options.fields)


def _render_csv_object_rows(
    rows: Sequence,
    fieldnames: Sequence[str],
) -> str:
    ordered_fieldnames = tuple(fieldnames)
    return _render_csv_table(
        ordered_fieldnames,
        (
            tuple(
                tabular_row_from_payload(row, ordered_fieldnames).get(fieldname)
                for fieldname in ordered_fieldnames
            )
            for row in rows
        ),
    )



logger = logging.getLogger(__name__)


BACKEND_KWARGS_ABSENT = BackendKwargsAbsent()


@singledispatch
def materialization_is_empty(value: MaterializationValue) -> bool:
    """Return whether a materialization payload carries no output data."""
    return False


@materialization_is_empty.register(type(None))
def none_materialization_is_empty(value: None) -> bool:
    return True


@materialization_is_empty.register(np.ndarray)
def numpy_materialization_is_empty(value: np.ndarray) -> bool:
    return value.size == 0


@materialization_is_empty.register(pd.DataFrame)
def dataframe_materialization_is_empty(value: pd.DataFrame) -> bool:
    return value.empty


@materialization_is_empty.register(pd.Series)
def series_materialization_is_empty(value: pd.Series) -> bool:
    return value.empty


@materialization_is_empty.register(Sized)
def sized_materialization_is_empty(value: Sized) -> bool:
    return len(value) == 0


def _tiff_stack_summary_path(paths: PathHelper, options: TiffStackOptions) -> str:
    return paths.related_output_path(options.summary_suffix)


def writer_for(
    options_type: type,
    *,
    primary_path: PrimaryPathSelector | None = None,
    candidate_paths: CandidatePathSelector | None = None,
    output_path_projection: OutputPathProjection | None = None,
    emits_variable_component_planes: Callable[
        [object, MaterializationValue], bool
    ] | None = None,
    uses_filename_source_identity: Callable[
        [object, MaterializationValue], bool
    ] | None = None,
):
    """Register a writer for a given options type.

    This is intentionally metaprogramming-friendly: adding a new format is
    defining one options dataclass and one function.
    """

    def decorator(fn: WriterFunction):
        if options_type in _WRITERS_BY_OPTIONS:
            raise ValueError(
                f"Writer already registered for options type {options_type.__name__}"
            )
        selected_primary_path = primary_path
        if selected_primary_path is None:
            selected_primary_path = PrimaryPathAuthority.first_output_path
        selected_candidate_paths = candidate_paths
        if selected_candidate_paths is None:
            selected_candidate_paths = (
                MaterializationCandidatePathAuthority.single_output
            )
        _WRITERS_BY_OPTIONS[options_type] = WriterSpec(
            options_type=options_type,
            write=fn,
            primary_path=selected_primary_path,
            candidate_paths=selected_candidate_paths,
            output_path_projection=output_path_projection,
            emits_variable_component_planes=emits_variable_component_planes,
            uses_filename_source_identity=uses_filename_source_identity,
        )
        return fn

    return decorator


@tabular_rows_from_payload.register(pd.DataFrame)
def dataframe_tabular_rows(
    data: pd.DataFrame,
    options: TabularExtractionOptions,
) -> TabularRows:
    del options
    return TabularRows(TabularRow(dict(row)) for row in data.to_dict(orient="records"))


@tabular_rows_from_payload.register(pd.Series)
def series_tabular_rows(
    data: pd.Series,
    options: TabularExtractionOptions,
) -> TabularRows:
    del options
    return TabularRows((TabularRow(dict(data.to_dict())),))


@tabular_rows_from_payload.register(ColumnarRows)
def columnar_rows_tabular_rows(
    data: ColumnarRows,
    options: TabularExtractionOptions,
) -> TabularRows:
    del options
    return TabularRows(
        (TabularRow(dict(row)) for row in data.row_mappings()),
        declared_fieldnames=tuple(field.name for field in data.fields),
    )


@singledispatch
def _mapping_column_length(value: MaterializationValue) -> int | None:
    """Return row count for a mapping value that behaves like a table column."""
    try:
        return len(value)  # type: ignore[arg-type]
    except TypeError:
        return None


@_mapping_column_length.register(np.ndarray)
def _ndarray_column_length(value: np.ndarray) -> int | None:
    """Return leading row count for an array column, or None for 0-D scalars."""
    return int(value.shape[0]) if value.shape else None


@_mapping_column_length.register(Mapping)
@_mapping_column_length.register(str)
@_mapping_column_length.register(bytes)
@_mapping_column_length.register(bytearray)
def _one_cell_column_length(value: MaterializationValue) -> None:
    """A mapping or a text value is one cell repeated on every row."""
    return None


def _mapping_column_value(
    value: MaterializationValue,
    row_index: int,
) -> MaterializationValue:
    """Return one row value from a column-like mapping value."""
    length = _mapping_column_length(value)
    if length is None:
        return value
    if row_index >= length:
        return value
    return value[row_index]  # type: ignore[index]


@tabular_rows_from_payload.register(Mapping)
def mapping_tabular_rows(
    data: Mapping,
    options: TabularExtractionOptions,
) -> TabularRows:
    """Project mapping-of-columns payloads into row mappings."""
    columns = {str(column): value for column, value in data.items()}
    field_names = tuple(options.fields) if options.fields else tuple(columns)
    column_lengths = tuple(
        length
        for field_name in field_names
        if field_name in columns
        for length in (_mapping_column_length(columns[field_name]),)
        if length is not None
    )
    row_count = max(column_lengths) if column_lengths else 1
    rows = TabularRows()
    for row_index in range(row_count):
        row = TabularRow(
            {
                field_name: _mapping_column_value(columns[field_name], row_index)
                for field_name in field_names
                if field_name in columns
            }
        )
        if should_add_slice_index(row, options.fields):
            row[SLICE_INDEX_FIELD] = row_index
        rows.append(row)
    return rows


def _render_json(data: MaterializationValue, options: JsonOptions) -> str:
    payload: MaterializationValue
    if options.requests_extraction():
        payload = build_tabular_rows(data, options)
    else:
        payload = data

    if options.wrap_list and isinstance(payload, list):
        payload = {"total_items": len(payload), "results": payload}

    return json.dumps(to_jsonable(payload), indent=options.indent)


@to_jsonable.register(pd.DataFrame)
def _jsonable_dataframe(value: pd.DataFrame) -> JsonValue:
    return to_jsonable(value.to_dict(orient="records"))


@to_jsonable.register(pd.Series)
def _jsonable_series(value: pd.Series) -> JsonValue:
    return to_jsonable(value.to_dict())


def register_single_file_writer(
    options_type: type,
    *,
    render: Callable,
    validate_payload: Callable | None = None,
    primary_path: PrimaryPathSelector | None = None,
) -> None:
    writer_for(options_type, primary_path=primary_path)(
        single_file_writer(render, validate_payload=validate_payload)
    )


register_single_file_writer(CsvOptions, render=csv_render)
register_single_file_writer(JsonOptions, render=_render_json)


register_single_file_writer(
    TextOptions,
    render=lambda payload, _options: payload,
    validate_payload=validate_text_payload,
)


def _image_relative_output_path(
    data: MaterializationValue,
    options: ImageFileOptions,
    context: MaterializationContext,
    *,
    sequence_index: int,
) -> str | None:
    template = options.relative_path_template
    if template is None:
        return None
    metadata = data.metadata
    source_identity = metadata.source_provenance.scalar_source_identity
    component_metadata = source_identity.component_metadata

    def replace_backreference(match: re.Match[str]) -> str:
        if component_metadata is None:
            raise ValueError(
                "Image materialization path template requires source component "
                f"metadata for {match.group('name')!r}."
            )
        value = source_metadata_value(component_metadata, match.group("name"))
        if value is None:
            raise ValueError(
                "Image materialization path template references undeclared source "
                f"metadata {match.group('name')!r}; available fields are "
                f"{tuple(component_metadata)!r}."
            )
        return value

    expanded = _NAMED_PATH_BACKREFERENCE.sub(
        replace_backreference,
        template,
    )
    expanded = _format_image_sequence_index(expanded, sequence_index)
    relative_path = _normalized_relative_materialization_path(expanded)
    scoped_relative_path = context.scoped_relative_path(
        relative_path,
        options.relative_path_scope,
    )
    return _relative_materialization_output_path(
        context.base_path,
        _normalized_relative_materialization_path(str(scoped_relative_path)),
    )


def image_file_emits_variable_component_planes(
    options: ImageFileOptions,
    data: MaterializationValue,
) -> bool:
    if not options.filename_identity.handle_image_file_emits_variable_component_planes(
        options
    ):
        return False
    return len(MaterializationInput.from_source(data, options).image_projected().items) > 1


def image_file_uses_filename_source_identity(
    options: ImageFileOptions,
    data: MaterializationValue,
) -> bool:
    del data
    return options.filename_identity.handle_image_file_uses_filename_source_identity


@writer_for(
    ImageFileOptions,
    candidate_paths=image_file_candidate_paths,
    emits_variable_component_planes=image_file_emits_variable_component_planes,
    uses_filename_source_identity=image_file_uses_filename_source_identity,
)
def write_image_file(
    data: MaterializationValue,
    options: ImageFileOptions,
    context: MaterializationContext,
) -> list[Output]:
    """Write image payloads through the nominal image serialization format."""
    materialization_input = MaterializationInput.from_source(
        data,
        options,
    ).image_projected()
    metadata_projection = RuntimePlaneStackAxisMetadataProjection(
        variable_components=context.variable_components,
        artifact_source_identity=context.artifact_source_identity,
    )
    projected_items = tuple(
        replace(
            item,
            value=metadata_projection.metadata_for_item(item).attach_to(item.value),
        )
        for item in materialization_input.items
    )
    if len(projected_items) > 1 and not materialization_emits_variable_component_planes(
        options, data
    ):
        projected_items = (MaterializationInputItem.from_payload(data),)

    paths = context.paths(options)
    source_stem_authority = SourceStemAuthority.from_processing_context(context.context)
    preserves_planned_path = (
        options.filename_identity.handle_write_image_file(options, paths)
    )
    outputs = []
    for sequence_index, item in enumerate(projected_items, start=1):
        path = _image_relative_output_path(
            item.value, options, context, sequence_index=sequence_index,
        )
        if path is None:
            if preserves_planned_path:
                path = paths.primary_output_path()
            else:
                filename = context.named_source_filename(
                    item.metadata, options.primary_output_suffix
                )
                if filename is None:
                    filename = (
                        source_stem_authority.required_source_stem(
                            item.metadata, context.artifact_filename_identity,
                        )
                        + options.primary_output_suffix
                    )
                path = str(paths.parent / filename)
        outputs.append((path, item))
    output_paths = tuple(path for path, _item in outputs)
    if len(set(output_paths)) != len(output_paths):
        raise ValueError(
            "Image materialization source identities produced duplicate paths: "
            f"{output_paths!r}."
        )
    return [
        Output.from_metadata(
            path=path,
            content=ImageFileFormat.require_path(path).prepare(item.value),
            metadata=item.metadata,
        )
        for path, item in outputs
    ]


def _file_bundle_outputs(
    data: MaterializationValue,
    context: MaterializationContext,
) -> list[Output]:
    if type(data) is not dict:
        raise TypeError("File bundle payload must be a built-in dict.")

    outputs: list[Output] = []
    normalized_paths: set[PurePosixPath] = set()
    for relative_value, content in data.items():
        relative_path = _normalized_relative_materialization_path(relative_value)
        if relative_path in normalized_paths:
            raise ValueError(
                f"File bundle contains duplicate normalized path {relative_path!s}."
            )
        normalized_paths.add(relative_path)
        output_path = _relative_materialization_output_path(
            context.base_path,
            relative_path,
        )
        outputs.append(
            _file_bundle_entry_output(
                content,
                output_path,
                context.sample_numbers_for_export(Path(relative_value)),
            )
        )
    return outputs


@singledispatch
def _file_bundle_entry_output(
    content: Output,
    path: str,
    sample_numbers: Mapping[str, tuple[int, ...]] | None,
) -> Output:
    """Return the output one file-bundle entry declares."""
    return content.for_file_bundle_entry(path, sample_numbers)


@_file_bundle_entry_output.register(str)
def _text_file_bundle_entry_output(content, path, sample_numbers) -> Output:
    return Utf8TextOutput.from_text(
        path=path, content=content, sample_numbers_by_axis=sample_numbers
    )


@_file_bundle_entry_output.register(bytes)
def _bytes_file_bundle_entry_output(content, path, sample_numbers) -> Output:
    return Output(path=path, content=content, sample_numbers_by_axis=sample_numbers)


@writer_for(FileBundleOptions)
def write_file_bundle(
    data: MaterializationValue,
    options: FileBundleOptions,
    context: MaterializationContext,
) -> list[Output]:
    """Write a validated insertion-ordered bundle beneath the artifact directory."""
    del options
    return _file_bundle_outputs(data, context)


def tiff_stack_emits_variable_component_planes(
    options: TiffStackOptions,
    data: MaterializationValue,
) -> bool:
    input_source = MaterializationInput.from_source(data, options)
    materialization_input = input_source.unprojected()
    metadata_input = input_source.runtime_slice_projected()
    slices = TiffStackSlicePayloadAuthority.slices(materialization_input)
    return len(slices) > 1 and len(metadata_input.items) == len(slices)


def tiff_stack_uses_filename_source_identity(
    options: TiffStackOptions,
    data: MaterializationValue,
) -> bool:
    return not tiff_stack_emits_variable_component_planes(options, data)


@writer_for(
    TiffStackOptions,
    candidate_paths=tiff_stack_candidate_paths,
    emits_variable_component_planes=tiff_stack_emits_variable_component_planes,
    uses_filename_source_identity=tiff_stack_uses_filename_source_identity,
)
def _write_tiff_stack(
    data: MaterializationValue,
    options: TiffStackOptions,
    ctx: MaterializationContext,
) -> list[Output]:
    input_source = MaterializationInput.from_source(data, options)
    materialization_input = input_source.unprojected()
    metadata_input = input_source.runtime_slice_projected()
    data = materialization_input.data
    paths = ctx.paths(options)

    if materialization_is_empty(data):
        summary_path = _tiff_stack_summary_path(paths, options)
        return [TextOutput(path=summary_path, content=options.empty_summary)]

    slices = TiffStackSlicePayloadAuthority.slices(materialization_input)

    slice_metadata = _TIFF_STACK_SLICE_METADATA.metadata_for_slices(
        metadata_input,
        len(slices),
        variable_components=ctx.variable_components,
        artifact_source_identity=ctx.artifact_source_identity,
    )

    outs: list[Output] = []
    for i, arr in enumerate(slices):
        filename = _tiff_stack_slice_path(
            paths,
            options,
            index=i,
            slice_count=len(slices),
        )
        out_arr = tiff_array_value_output_array(arr, options)
        outs.append(
            Output.from_metadata(
                path=filename,
                content=out_arr,
                metadata=slice_metadata[i],
            )
        )

    summary_path = _tiff_stack_summary_path(paths, options)
    _first_array_value = slices[0] if slices else None
    source_path = paths.source_identity_base_path()
    if source_path is not None:
        base_filename_pattern = (
            source_path.name
            if len(slices) == 1
            else f"{paths.primary_output_basename()}" f"{options.slice_pattern}"
        )
    else:
        base_filename_pattern = f"{paths.name}{options.slice_pattern}"
    summary_content = (
        f"Images saved: {len(slices)} files\n"
        f"Base filename pattern: {base_filename_pattern}\n"
        f"Image dtype: {tiff_array_value_dtype_name(_first_array_value)}\n"
        f"Image shape: {tiff_array_value_shape_text(_first_array_value)}\n"
    )
    outs.append(TextOutput(path=summary_path, content=summary_content))
    return outs


def materialization_outputs(
    spec: MaterializationSpec,
    data: MaterializationValue,
    path: str,
    filemanager: FileManager,
    context: ExecutingContext | None = None,
    extra_inputs: dict | None = None,
    *,
    artifact_source_identity: SourceImageIdentity | None = None,
    artifact_filename_identity: SourceImageIdentity | None = None,
    variable_components: Sequence[type[Axis]] = (),
    source_paths: Sequence[str] = (),
    pipeline_position: int | None = None,
    output_plan: ArtifactOutputPlan,
) -> tuple[Output, ...]:
    """Derive selected writer outputs without saving."""

    materialization_context = MaterializationContext.for_spec(
        spec,
        base_path=path,
        filemanager=filemanager,
        context=context,
        extra_inputs=extra_inputs,
        artifact_source_identity=artifact_source_identity,
        artifact_filename_identity=artifact_filename_identity,
        variable_components=variable_components,
        source_paths=source_paths,
        pipeline_position=pipeline_position,
        output_plan=output_plan,
    )
    return MaterializationBatch.render(
        spec,
        data,
        materialization_context,
    ).outputs


def prepare_materialization(
    spec: MaterializationSpec,
    data: MaterializationValue,
    path: str,
    filemanager: FileManager,
    backends: Sequence[str] | str,
    backend_kwargs: BackendKwargsInput = BACKEND_KWARGS_ABSENT,
    context: ExecutingContext | None = None,
    extra_inputs: dict | None = None,
    *,
    artifact_source_identity: SourceImageIdentity | None = None,
    artifact_filename_identity: SourceImageIdentity | None = None,
    variable_components: Sequence[type[Axis]] = (),
    source_paths: Sequence[str] = (),
    pipeline_position: int | None = None,
    output_plan: ArtifactOutputPlan,
) -> MaterializationBatch:
    """Prepare one exact batch for saving and immediate publication."""

    normalized_backends = normalize_backend_sequence(backends)
    validate_allowed_backends(spec, normalized_backends)
    effective_backend_kwargs = normalize_backend_kwargs(backend_kwargs)

    ctx = MaterializationContext.for_spec(
        spec,
        base_path=path,
        filemanager=filemanager,
        backends=normalized_backends,
        backend_kwargs=effective_backend_kwargs,
        context=context,
        extra_inputs=extra_inputs,
        artifact_source_identity=artifact_source_identity,
        artifact_filename_identity=artifact_filename_identity,
        variable_components=variable_components,
        source_paths=source_paths,
        pipeline_position=pipeline_position,
        output_plan=output_plan,
    )

    return MaterializationBatch.render(spec, data, ctx)


def materialize(
    spec: MaterializationSpec,
    data: MaterializationValue,
    path: str,
    filemanager: FileManager,
    backends: Sequence[str] | str,
    backend_kwargs: BackendKwargsInput = BACKEND_KWARGS_ABSENT,
    context: ExecutingContext | None = None,
    extra_inputs: dict | None = None,
    *,
    artifact_source_identity: SourceImageIdentity | None = None,
    artifact_filename_identity: SourceImageIdentity | None = None,
    variable_components: Sequence[type[Axis]] = (),
    source_paths: Sequence[str] = (),
    pipeline_position: int | None = None,
    output_plan: ArtifactOutputPlan,
) -> str:
    """Materialize data and return the primary path derived from its writer batch."""
    batch = prepare_materialization(
        spec,
        data,
        path,
        filemanager,
        backends,
        backend_kwargs,
        context=context,
        extra_inputs=extra_inputs,
        artifact_source_identity=artifact_source_identity,
        artifact_filename_identity=artifact_filename_identity,
        variable_components=variable_components,
        source_paths=source_paths,
        pipeline_position=pipeline_position,
        output_plan=output_plan,
    )
    batch.save()
    return batch.primary_path


UINT8_DTYPE: np.dtype = np.dtype("uint8")


def tiff_array_value_output_array(value: MaterializationValue, options: TiffStackOptions) -> MaterializationValue:
    if options.normalize_uint8:
        return tiff_array_value_as_uint8(value)
    return value


def tiff_array_value_as_uint8(value: MaterializationValue) -> MaterializationValue:
    array = np.asarray(value)
    if array.dtype == UINT8_DTYPE:
        return value
    max_val = tiff_array_value_max_value(array)
    if max_val <= 1.0:
        return (array * 255).astype(UINT8_DTYPE)
    return array.astype(UINT8_DTYPE)


def tiff_array_value_max_value(array: np.ndarray) -> float:
    if array.size == 0:
        return 0.0
    return float(np.max(array))


def tiff_array_value_dtype_name(value: MaterializationValue) -> str:
    if value is None:
        return "unknown"
    return str(np.asarray(value).dtype)


def tiff_array_value_shape_text(value: MaterializationValue) -> str:
    if value is None:
        return "unknown"
    return str(np.shape(value))
