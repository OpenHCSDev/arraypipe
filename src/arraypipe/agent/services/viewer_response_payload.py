"""Typed wire-mapping decoder for viewer window control responses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Generic, TypeVar, cast

from arraypipe.agent.dto.viewer import (
    ViewerWindowDescriptor,
    ViewerWindowLayerDescriptor,
    ViewerWindowLayerPayloads,
    ViewerWindowLayerState,
    ViewerWindowPayloadRecord,
)
from arraypipe.agent.dto.viewer_measurement_dto import (
    ViewerWindowIntensityPayloadIdentity,
)
from arraypipe.runtime.viewer.viewer_array_summary import ViewerArrayValueSummary
from arraypipe.runtime.viewer.viewer_control_protocol import ViewerControlField
from arraypipe.runtime.viewer.viewer_payload_summary import (
    ViewerPayloadField,
    ViewerPayloadSummary,
)
from arraypipe.runtime.viewer.viewer_protocol import (
    ViewerControlResponseField,
    ViewerDescriptorField,
    ViewerLayerField,
)
from polystore.streaming.identity import StreamProducerIdentity
from python_introspect import JsonObject, JsonValue
from python_introspect.validation import validate_annotation_value
from zmqruntime.viewer_protocol import (
    ViewerNativeImageIntensityPresentation,
    ViewerNativeLayerTransform,
)

OptionalViewerFieldT = TypeVar("OptionalViewerFieldT")


@dataclass(frozen=True, slots=True)
class ViewerWindowHeader:
    """Decoded viewer window header shared across state and payload responses."""

    viewer: ViewerWindowDescriptor
    layer_count: int
    layer_payloads: tuple[JsonValue, ...]


@dataclass(frozen=True, slots=True)
class TypedViewerResponseField(Generic[OptionalViewerFieldT]):
    """One viewer wire field bound to its expected value type."""

    field: ViewerResponseField
    expected_type: type[OptionalViewerFieldT]

    def required_tuple(self) -> tuple[OptionalViewerFieldT, ...]:
        values = self.field.required_sequence()
        for value in values:
            if not isinstance(value, self.expected_type):
                type_name = self.expected_type.__name__
                raise TypeError(
                    f"Viewer response field {self.field.field_name!r} values must be {type_name}."
                )
        return values

    def _is_missing(self) -> bool:
        return self.field.field_name not in self.field.payload

    def optional_tuple(self) -> tuple[OptionalViewerFieldT, ...]:
        if self._is_missing():
            return ()
        return self.required_tuple()

    def required_scalar(
        self,
        expected_description: str,
    ) -> OptionalViewerFieldT:
        if self._is_missing():
            raise KeyError(
                f"Viewer response missing required field {self.field.field_name!r}."
            )
        value = self.field.payload[self.field.field_name]
        if self.expected_type is int and isinstance(value, bool):
            raise TypeError(
                f"Viewer response field {self.field.field_name!r} must be {expected_description}."
            )
        if not isinstance(value, self.expected_type):
            raise TypeError(
                f"Viewer response field {self.field.field_name!r} must be {expected_description}."
            )
        return value

    def optional(
        self,
        *,
        default: OptionalViewerFieldT | None = None,
    ) -> OptionalViewerFieldT | None:
        if self._is_missing():
            return default
        value = self.field.payload[self.field.field_name]
        if value is None:
            return default
        try:
            validate_annotation_value(
                self.expected_type,
                value,
                path=f"Viewer response field {self.field.field_name!r}",
            )
        except TypeError as error:
            type_name = self.expected_type.__name__
            raise TypeError(
                f"Viewer response field {self.field.field_name!r} must be a {type_name}."
            ) from error
        return value


@dataclass(frozen=True, slots=True)
class ViewerResponseField:
    """One named field bound to a viewer wire response mapping."""

    payload: Mapping[str, JsonValue]
    field_name: str

    def typed(
        self,
        expected_type: type[OptionalViewerFieldT],
    ) -> TypedViewerResponseField[OptionalViewerFieldT]:
        """Bind an expected element or scalar type to this response field."""
        return TypedViewerResponseField(self, expected_type)

    def required_child(self) -> ViewerResponsePayload:
        """Return a nested required mapping wrapped as a payload reader."""
        return ViewerResponsePayload(self.required_mapping())

    def required_mapping(self) -> JsonObject:
        if self.field_name not in self.payload:
            raise KeyError(
                f"Viewer response missing required field {self.field_name!r}."
            )
        value = self.payload[self.field_name]
        if not isinstance(value, Mapping):
            raise TypeError(
                f"Viewer response field {self.field_name!r} must be a mapping."
            )
        return dict(value)

    def optional_mapping(self) -> JsonObject:
        if self.field_name not in self.payload:
            return {}
        value = self.payload[self.field_name]
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError(
                f"Viewer response field {self.field_name!r} must be a mapping."
            )
        return dict(value)

    def required_sequence(self) -> tuple[JsonValue, ...]:
        if self.field_name not in self.payload:
            raise KeyError(
                f"Viewer response missing required field {self.field_name!r}."
            )
        value = self.payload[self.field_name]
        if not isinstance(value, (list, tuple)):
            raise TypeError(
                f"Viewer response field {self.field_name!r} must be a sequence."
            )
        return tuple(value)

    def required_sequence_tuple(self) -> tuple[tuple[JsonValue, ...], ...]:
        values = self.required_sequence()
        coordinates: list[tuple[JsonValue, ...]] = []
        for value in values:
            if not isinstance(value, (list, tuple)):
                raise TypeError(
                    f"Viewer response field {self.field_name!r} values must be sequences."
                )
            coordinates.append(tuple(value))
        return tuple(coordinates)

    def required_mapping_tuple(self) -> tuple[JsonObject, ...]:
        values = self.required_sequence()
        mappings: list[JsonObject] = []
        for value in values:
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"Viewer response field {self.field_name!r} values must be mappings."
                )
            mappings.append(dict(value))
        return tuple(mappings)

    def required_numeric_pair(self) -> tuple[float, float]:
        values = self.required_sequence()
        if len(values) != 2 or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in values
        ):
            raise TypeError(
                f"Viewer response field {self.field_name!r} must be a numeric pair."
            )
        pair = (
            float(cast(int | float, values[0])),
            float(cast(int | float, values[1])),
        )
        if not all(isfinite(value) for value in pair):
            raise ValueError(
                f"Viewer response field {self.field_name!r} values must be finite."
            )
        return pair

    def required_axis_indices(self) -> dict[str, int]:
        mapping = self.required_mapping()
        if any(
            not isinstance(axis_name, str)
            or not axis_name
            or isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            for axis_name, index in mapping.items()
        ):
            raise TypeError(
                f"Viewer response field {self.field_name!r} must map non-empty axis "
                "names to nonnegative integers."
            )
        return {
            str(axis_name): cast(int, index) for axis_name, index in mapping.items()
        }

    def required_nonnegative_count(self) -> int:
        value = self.typed(int).required_scalar("an integer")
        if isinstance(value, bool) or value < 0:
            raise ValueError(
                f"Viewer response field {self.field_name!r} must be nonnegative."
            )
        return value


@dataclass(frozen=True, slots=True)
class ViewerResponsePayload:
    """One viewer wire response mapping with typed boundary field decoders."""

    payload: Mapping[str, JsonValue]

    @classmethod
    def from_value(
        cls,
        payload: JsonValue,
        *,
        entry_label: str,
    ) -> ViewerResponsePayload:
        """Admit a raw JSON value as a viewer wire mapping."""
        if not isinstance(payload, Mapping):
            raise TypeError(f"{entry_label} must be mappings.")
        return cls(payload)

    def __getitem__(self, field_name: str) -> ViewerResponseField:
        """Bind typed decoding operations to one named field of this payload."""
        return ViewerResponseField(self.payload, field_name)

    def viewer_descriptor(self) -> ViewerWindowDescriptor:
        """Decode one viewer window descriptor mapping."""
        return ViewerWindowDescriptor.from_wire_fields(
            viewer_wire_value=self[ViewerDescriptorField.TYPE]
            .typed(str)
            .required_scalar("a string"),
            title=self[ViewerDescriptorField.TITLE]
            .typed(str)
            .required_scalar("a string"),
        )

    def window_header(self) -> ViewerWindowHeader:
        """Decode the shared header fields of a viewer state or payload response."""
        return ViewerWindowHeader(
            viewer=self[ViewerControlField.VIEWER].required_child().viewer_descriptor(),
            layer_count=self[ViewerControlField.LAYER_COUNT]
            .typed(int)
            .required_scalar("an integer"),
            layer_payloads=self[ViewerControlField.LAYERS].required_sequence(),
        )

    def layer_descriptor(self) -> ViewerWindowLayerDescriptor:
        """Decode the common descriptor header of one layer entry."""
        producer_payloads = self[
            ViewerLayerField.PRODUCER_IDENTITIES
        ].required_mapping_tuple()
        return ViewerWindowLayerDescriptor(
            route_key=self[ViewerLayerField.ROUTE_KEY]
            .typed(str)
            .required_scalar("a string"),
            title=self[ViewerLayerField.TITLE].typed(str).optional(),
            mounted=self[ViewerLayerField.MOUNTED]
            .typed(bool)
            .required_scalar("a boolean"),
            item_count=self[ViewerLayerField.ITEM_COUNT]
            .typed(int)
            .required_scalar("an integer"),
            producer_identities=tuple(
                StreamProducerIdentity.from_payload(producer_payload)
                for producer_payload in producer_payloads
            ),
            axis_labels=self[ViewerLayerField.AXIS_LABELS].typed(str).required_tuple(),
            stack_axes=self[ViewerLayerField.STACK_AXES].typed(str).required_tuple(),
            pending_update=self[ViewerLayerField.PENDING_UPDATE]
            .typed(bool)
            .required_scalar("a boolean"),
        )

    def intensity_payload_identity(self) -> ViewerWindowIntensityPayloadIdentity:
        """Decode one matched intensity-window payload identity."""
        return ViewerWindowIntensityPayloadIdentity(
            path=self[ViewerPayloadField.PATH].typed(str).required_scalar("a string"),
            components=self[ViewerPayloadField.COMPONENTS].required_mapping(),
            axis_indices=self[ViewerPayloadField.AXIS_INDICES]
            .typed(int)
            .required_tuple(),
            aggregate_axis_indices=self[ViewerPayloadField.AGGREGATE_AXIS_INDICES]
            .typed(int)
            .required_tuple(),
        )

    def payload_record(
        self,
        *,
        payload_record_type: type[ViewerWindowPayloadRecord],
    ) -> ViewerWindowPayloadRecord:
        """Decode one viewer payload record entry."""
        return payload_record_type(
            route_key=self[ViewerPayloadField.ROUTE_KEY]
            .typed(str)
            .required_scalar("a string"),
            data_type=self[ViewerPayloadField.DATA_TYPE]
            .typed(str)
            .required_scalar("a string"),
            path=self[ViewerPayloadField.PATH].typed(str).required_scalar("a string"),
            components=self[ViewerPayloadField.COMPONENTS].required_mapping(),
            axis_indices=self[ViewerPayloadField.AXIS_INDICES]
            .typed(int)
            .required_tuple(),
            aggregate_axis_indices=self[ViewerPayloadField.AGGREGATE_AXIS_INDICES]
            .typed(int)
            .required_tuple(),
            summary=ViewerPayloadSummary.from_wire_mapping(
                self[ViewerPayloadField.SUMMARY].required_mapping()
            ),
            array_values=self[ViewerPayloadField.ARRAY_VALUES].required_sequence(),
            array_value_summary=ViewerArrayValueSummary.from_wire_mapping(
                self[ViewerPayloadField.ARRAY_VALUE_SUMMARY].optional_mapping()
            ),
            shape_payloads=self[
                ViewerPayloadField.SHAPE_PAYLOADS
            ].required_mapping_tuple(),
        )

    def layer_payloads(
        self,
        *,
        payload_record_type: type[ViewerWindowPayloadRecord],
    ) -> ViewerWindowLayerPayloads:
        """Decode one layer payload bundle entry."""
        header = self.layer_descriptor()
        payload_records = self[ViewerLayerField.PAYLOADS].required_sequence()
        return ViewerWindowLayerPayloads(
            route_key=header.route_key,
            title=header.title,
            mounted=header.mounted,
            item_count=header.item_count,
            producer_identities=header.producer_identities,
            axis_labels=header.axis_labels,
            stack_axes=header.stack_axes,
            pending_update=header.pending_update,
            payloads=tuple(
                ViewerResponsePayload.from_value(
                    payload_record,
                    entry_label="Viewer payload records",
                ).payload_record(payload_record_type=payload_record_type)
                for payload_record in payload_records
            ),
        )

    def layer_state(self) -> ViewerWindowLayerState:
        """Decode one layer state entry."""
        header = self.layer_descriptor()
        component_values = self[
            ViewerLayerField.COMPONENT_VALUES
        ].required_mapping_tuple()
        payload_summaries = tuple(
            ViewerPayloadSummary.from_wire_mapping(summary)
            for summary in self[
                ViewerLayerField.PAYLOAD_SUMMARIES
            ].required_mapping_tuple()
        )
        return ViewerWindowLayerState(
            route_key=header.route_key,
            title=header.title,
            mounted=header.mounted,
            item_count=header.item_count,
            producer_identities=header.producer_identities,
            data_types=self[ViewerLayerField.DATA_TYPES].typed(str).required_tuple(),
            component_values=component_values,
            component_value_count=self[ViewerLayerField.COMPONENT_VALUE_COUNT]
            .typed(int)
            .optional(default=len(component_values)),
            component_values_truncated=self[
                ViewerLayerField.COMPONENT_VALUES_TRUNCATED
            ]
            .typed(bool)
            .optional()
            or False,
            payload_summaries=payload_summaries,
            payload_summary_count=self[ViewerLayerField.PAYLOAD_SUMMARY_COUNT]
            .typed(int)
            .optional(default=len(payload_summaries)),
            payload_summaries_truncated=self[
                ViewerLayerField.PAYLOAD_SUMMARIES_TRUNCATED
            ]
            .typed(bool)
            .optional()
            or False,
            axis_labels=header.axis_labels,
            stack_axes=header.stack_axes,
            axis_offsets=self[ViewerLayerField.AXIS_OFFSETS]
            .typed(int)
            .required_tuple(),
            scalar_labels=self[ViewerLayerField.SCALAR_LABELS]
            .typed(str)
            .required_tuple(),
            labels=self[ViewerLayerField.LABELS].required_mapping(),
            axis_component_values=self[
                ViewerLayerField.AXIS_COMPONENT_VALUES
            ].required_mapping(),
            routed_component_values=self[
                ViewerLayerField.ROUTED_COMPONENT_VALUES
            ].required_mapping(),
            routed_component_coordinates=tuple(
                self[
                    ViewerLayerField.ROUTED_COMPONENT_COORDINATES
                ].required_sequence_tuple()
            ),
            data_shape=self[ViewerLayerField.DATA_SHAPE].typed(int).required_tuple(),
            native_transform=ViewerNativeLayerTransform.from_wire_mapping(
                self[ViewerLayerField.NATIVE_TRANSFORM].required_mapping()
            ),
            native_intensity=(
                None
                if self.payload[ViewerLayerField.NATIVE_INTENSITY.value] is None
                else ViewerNativeImageIntensityPresentation.from_wire_mapping(
                    self[ViewerLayerField.NATIVE_INTENSITY].required_mapping()
                )
            ),
            visible=self[ViewerLayerField.VISIBLE]
            .typed(bool)
            .required_scalar("a boolean"),
            selected=self[ViewerLayerField.SELECTED]
            .typed(bool)
            .required_scalar("a boolean"),
            feature_row_count=self[ViewerLayerField.FEATURE_ROW_COUNT]
            .typed(int)
            .optional()
            or 0,
            selected_data_indices=self[ViewerLayerField.SELECTED_DATA_INDICES]
            .typed(int)
            .optional_tuple(),
            pending_update=header.pending_update,
        )


@dataclass(frozen=True, slots=True)
class ViewerControlResponsePayload(ViewerResponsePayload):
    """Top-level viewer control wire response with eagerly decoded status."""

    status: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "status",
            self[ViewerControlResponseField.STATUS]
            .typed(str)
            .required_scalar("a string"),
        )

    def error_message(self) -> str:
        """Return the required error message string."""
        return (
            self[ViewerControlResponseField.MESSAGE]
            .typed(str)
            .required_scalar("a string")
        )
