from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import ClassVar, TypeAlias

import numpy as np
from arraypipe.materialization.backend_saver import NormalizedBackendKwargs
from arraypipe.materialization.contracts import (
    _WRITERS_BY_OPTIONS,
    MaterializationContext,
    MaterializationSpec,
    WriterSpec,
)
from arraypipe.materialization.input_projections import MaterializationInput
from arraypipe.materialization.options import (
    TextOptions,
    TiffStackOptions,
)
from arraypipe.materialization.outputs import (
    BackendCallKwargs,
    MaterializationValue,
    Output,
    SavedMaterializationOutputs,
    TextOutput,
)



@dataclass(frozen=True)
class BackendKwargsAbsent:
    """Default backend kwargs variant for callers that do not provide overrides."""

    def items(self) -> tuple[()]:
        return ()


BackendKwargsValue: TypeAlias = "BackendCallKwargs | Mapping[str, MaterializationValue]"


BackendKwargs: TypeAlias = dict[str, BackendKwargsValue]


BackendKwargsInput = BackendKwargs | BackendKwargsAbsent


class BackendKwargsAuthority:
    """Normalize absent/present backend kwargs variants."""

    @staticmethod
    def normalize(backend_kwargs: BackendKwargsInput) -> NormalizedBackendKwargs:
        return {
            backend: BackendCallKwargs.from_value(value)
            for backend, value in backend_kwargs.items()
        }


class SingleFileWriterAuthority:
    """Create writers for formats that produce one file from one payload."""

    @staticmethod
    def writer(
        render: Callable,
        *,
        validate_payload: Callable | None = None,
    ) -> Callable:
        def write(
            data: MaterializationValue, options, ctx: MaterializationContext
        ) -> list[Output]:
            materialization_input = MaterializationInput.from_source(
                data, options
            ).unprojected()
            payload = materialization_input.data
            if validate_payload is not None:
                validate_payload(payload, options)
            return [
                TextOutput(
                    path=ctx.paths(options).primary_output_path(),
                    content=render(payload, options),
                )
            ]

        return write


class TextPayloadAuthority:
    """Validate text materialization payloads."""

    @staticmethod
    def validate(payload: MaterializationValue, options: TextOptions) -> None:
        del options
        if not isinstance(payload, str):
            raise TypeError(
                f"TextOptions expects a str payload, got {payload.__class__.__name__}"
            )


@dataclass(frozen=True, slots=True)
class TiffArrayValue:
    """Own array inspection and normalization for one TIFF stack payload."""

    value: MaterializationValue

    UINT8_DTYPE: ClassVar[np.dtype] = np.dtype("uint8")

    def output_array(self, options: TiffStackOptions) -> MaterializationValue:
        if options.normalize_uint8:
            return self.as_uint8()
        return self.value

    def as_uint8(self) -> MaterializationValue:
        array = np.asarray(self.value)
        if array.dtype == self.UINT8_DTYPE:
            return self.value
        max_val = self.max_value(array)
        if max_val <= 1.0:
            return (array * 255).astype(self.UINT8_DTYPE)
        return array.astype(self.UINT8_DTYPE)

    @staticmethod
    def max_value(array: np.ndarray) -> float:
        if array.size == 0:
            return 0.0
        return float(np.max(array))

    def dtype_name(self) -> str:
        if self.value is None:
            return "unknown"
        return str(np.asarray(self.value).dtype)

    def shape_text(self) -> str:
        if self.value is None:
            return "unknown"
        return str(np.shape(self.value))


class BackendSequenceAuthority:
    """Normalize materialization backend declarations."""

    @staticmethod
    def normalize(backends: Sequence[str] | str) -> list[str]:
        if isinstance(backends, str):
            return [backends]
        return list(backends)


class AllowedBackendsAuthority:
    """Validate materialization backends against the spec allow-list."""

    @staticmethod
    def validate(spec: MaterializationSpec, backends: list[str]) -> None:
        invalid = spec.disallowed_backends(backends)
        if invalid:
            raise ValueError(
                f"Backend(s) {invalid} not in allowed backends for this spec: "
                f"{spec.allowed_backends}"
            )


@dataclass(frozen=True)
class MaterializationBatch:
    """One rendered writer batch shared by saving and immediate publication."""

    context: MaterializationContext
    output_groups: tuple[tuple[WriterSpec, tuple[Output, ...]], ...]
    primary: int

    @classmethod
    def render(
        cls,
        spec: MaterializationSpec,
        data: MaterializationValue,
        context: MaterializationContext,
    ) -> MaterializationBatch:
        context = replace(context, materialization_spec=spec)
        groups = tuple(
            (
                writer,
                tuple(
                    context.apply_output_context(output)
                    for output in writer.outputs(data, options, context)
                ),
            )
            for options in spec.outputs
            for writer in (_WRITERS_BY_OPTIONS[options.__class__],)
        )
        return cls(context=context, output_groups=groups, primary=spec.primary)

    @property
    def outputs(self) -> tuple[Output, ...]:
        return tuple(
            output for _writer, outputs in self.output_groups for output in outputs
        )

    @property
    def primary_path(self) -> str:
        writer, outputs = self.output_groups[self.primary]
        return writer.primary_path(list(outputs))

    def save(self) -> SavedMaterializationOutputs:
        """Return only outputs accepted and successfully saved by each backend."""
        saved: dict[str, tuple[Output, ...]] = {}
        saver = self.context.saver
        for _writer, outputs in self.output_groups:
            for backend, saved_outputs in saver.save_all(outputs).items():
                saved[backend] = (*saved.get(backend, ()), *saved_outputs)
        return SavedMaterializationOutputs(MappingProxyType(saved))
