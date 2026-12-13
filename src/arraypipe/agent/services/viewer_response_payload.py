"""Typed wire-mapping decoder for viewer window control responses."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import TypeVar, cast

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

    def status(self) -> str:
        """Return the required response status string."""
        return self.required_scalar(
            ViewerControlResponseField.STATUS, str, "a string"
        )

    def error_message(self) -> str:
        """Return the required error message string."""
        return self.required_scalar(
            ViewerControlResponseField.MESSAGE, str, "a string"
        )

    def required_child(self, field_name: str) -> ViewerResponsePayload:
        """Return a nested required mapping wrapped as a payload reader."""
        return ViewerResponsePayload(self.required_mapping(field_name))

    def required_mapping(self, field_name: str) -> JsonObject:
        if field_name not in self.payload:
            raise KeyError(f"Viewer response missing required field {field_name!r}.")
        value = self.payload[field_name]
        if not isinstance(value, Mapping):
            raise TypeError(f"Viewer response field {field_name!r} must be a mapping.")
        return dict(value)

    def optional_mapping(self, field_name: str) -> JsonObject:
        if field_name not in self.payload:
            return {}
        value = self.payload[field_name]
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise TypeError(f"Viewer response field {field_name!r} must be a mapping.")
        return dict(value)

    def required_sequence(self, field_name: str) -> tuple[JsonValue, ...]:
        if field_name not in self.payload:
            raise KeyError(f"Viewer response missing required field {field_name!r}.")
        value = self.payload[field_name]
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"Viewer response field {field_name!r} must be a sequence.")
        return tuple(value)

    def required_sequence_tuple(
        self, field_name: str
    ) -> tuple[tuple[JsonValue, ...], ...]:
        values = self.required_sequence(field_name)
        coordinates: list[tuple[JsonValue, ...]] = []
        for value in values:
            if not isinstance(value, (list, tuple)):
                raise TypeError(
                    f"Viewer response field {field_name!r} values must be sequences."
                )
            coordinates.append(tuple(value))
        return tuple(coordinates)

    def sequence_length(self, field_name: str) -> int:
        if field_name not in self.payload:
            return 0
        value = self.payload[field_name]
        if not isinstance(value, (list, tuple)):
            return 0
        return len(value)

    def required_typed_tuple(
        self,
        field_name: str,
        expected_type: type[OptionalViewerFieldT],
    ) -> tuple[OptionalViewerFieldT, ...]:
        values = self.required_sequence(field_name)
        for value in values:
            if not isinstance(value, expected_type):
                type_name = expected_type.__name__
                raise TypeError(
                    f"Viewer response field {field_name!r} values must be {type_name}."
                )
        return values

    def optional_typed_tuple(
        self,
        field_name: str,
        expected_type: type[OptionalViewerFieldT],
    ) -> tuple[OptionalViewerFieldT, ...]:
        if field_name not in self.payload:
            return ()
        return self.required_typed_tuple(field_name, expected_type)

    def required_mapping_tuple(self, field_name: str) -> tuple[JsonObject, ...]:
        values = self.required_sequence(field_name)
        mappings: list[JsonObject] = []
        for value in values:
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"Viewer response field {field_name!r} values must be mappings."
                )
            mappings.append(dict(value))
        return tuple(mappings)

    def required_scalar(
        self,
        field_name: str,
        expected_type: type[OptionalViewerFieldT],
        expected_description: str,
    ) -> OptionalViewerFieldT:
        if field_name not in self.payload:
            raise KeyError(f"Viewer response missing required field {field_name!r}.")
        value = self.payload[field_name]
        if expected_type is int and isinstance(value, bool):
            raise TypeError(
                f"Viewer response field {field_name!r} must be {expected_description}."
            )
        if not isinstance(value, expected_type):
            raise TypeError(
                f"Viewer response field {field_name!r} must be {expected_description}."
            )
        return value

    def optional_typed(
        self,
        field_name: str,
        expected_type: type[OptionalViewerFieldT],
        *,
        default: OptionalViewerFieldT | None = None,
    ) -> OptionalViewerFieldT | None:
        if field_name not in self.payload:
            return default
        value = self.payload[field_name]
        if value is None:
            return default
        try:
            validate_annotation_value(
                expected_type, value, path=f"Viewer response field {field_name!r}"
            )
        except TypeError as error:
            type_name = expected_type.__name__
            raise TypeError(
                f"Viewer response field {field_name!r} must be a {type_name}."
            ) from error
        return value

    def required_numeric_pair(self, field_name: str) -> tuple[float, float]:
        values = self.required_sequence(field_name)
        if len(values) != 2 or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in values
        ):
            raise TypeError(
                f"Viewer response field {field_name!r} must be a numeric pair."
            )
        pair = (
            float(cast(int | float, values[0])),
            float(cast(int | float, values[1])),
        )
        if not all(isfinite(value) for value in pair):
            raise ValueError(
                f"Viewer response field {field_name!r} values must be finite."
            )
        return pair

    def required_axis_indices(self, field_name: str) -> dict[str, int]:
        mapping = self.required_mapping(field_name)
        if any(
            not isinstance(axis_name, str)
            or not axis_name
            or isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            for axis_name, index in mapping.items()
        ):
            raise TypeError(
                f"Viewer response field {field_name!r} must map non-empty axis "
                "names to nonnegative integers."
            )
        return {
            str(axis_name): cast(int, index) for axis_name, index in mapping.items()
        }

    def required_nonnegative_count(self, field_name: str) -> int:
        value = self.required_scalar(field_name, int, "an integer")
        if isinstance(value, bool) or value < 0:
            raise ValueError(
                f"Viewer response field {field_name!r} must be nonnegative."
            )
        return value

    def viewer_descriptor(self) -> ViewerWindowDescriptor:
        """Decode one viewer window descriptor mapping."""
        return ViewerWindowDescriptor.from_wire_fields(
            viewer_wire_value=self.required_scalar(
                ViewerDescriptorField.TYPE, str, "a string"
            ),
            title=self.required_scalar(
                ViewerDescriptorField.TITLE, str, "a string"
            ),
        )

    def window_header(self) -> ViewerWindowHeader:
        """Decode the shared header fields of a viewer state or payload response."""
        return ViewerWindowHeader(
            viewer=self.required_child(ViewerControlField.VIEWER).viewer_descriptor(),
            layer_count=self.required_scalar(
                ViewerControlField.LAYER_COUNT, int, "an integer"
            ),
            layer_payloads=self.required_sequence(ViewerControlField.LAYERS),
        )

    def layer_descriptor(self) -> ViewerWindowLayerDescriptor:
        """Decode the common descriptor header of one layer entry."""
        producer_payloads = self.required_mapping_tuple(
            ViewerLayerField.PRODUCER_IDENTITIES
        )
        return ViewerWindowLayerDescriptor(
            route_key=self.required_scalar(
                ViewerLayerField.ROUTE_KEY, str, "a string"
            ),
            title=self.optional_typed(ViewerLayerField.TITLE, str),
            mounted=self.required_scalar(
                ViewerLayerField.MOUNTED, bool, "a boolean"
            ),
            item_count=self.required_scalar(
                ViewerLayerField.ITEM_COUNT, int, "an integer"
            ),
            producer_identities=tuple(
                StreamProducerIdentity.from_payload(producer_payload)
                for producer_payload in producer_payloads
            ),
            axis_labels=self.required_typed_tuple(
                ViewerLayerField.AXIS_LABELS, str
            ),
            stack_axes=self.required_typed_tuple(
                ViewerLayerField.STACK_AXES, str
            ),
            pending_update=self.required_scalar(
                ViewerLayerField.PENDING_UPDATE, bool, "a boolean"
            ),
        )

    def intensity_payload_identity(self) -> ViewerWindowIntensityPayloadIdentity:
        """Decode one matched intensity-window payload identity."""
        return ViewerWindowIntensityPayloadIdentity(
            path=self.required_scalar(ViewerPayloadField.PATH, str, "a string"),
            components=self.required_mapping(ViewerPayloadField.COMPONENTS),
            axis_indices=self.required_typed_tuple(
                ViewerPayloadField.AXIS_INDICES, int
            ),
            aggregate_axis_indices=self.required_typed_tuple(
                ViewerPayloadField.AGGREGATE_AXIS_INDICES, int
            ),
        )

    def payload_record(
        self,
        *,
        payload_record_type: type[ViewerWindowPayloadRecord],
    ) -> ViewerWindowPayloadRecord:
        """Decode one viewer payload record entry."""
        return payload_record_type(
            route_key=self.required_scalar(
                ViewerPayloadField.ROUTE_KEY, str, "a string"
            ),
            data_type=self.required_scalar(
                ViewerPayloadField.DATA_TYPE, str, "a string"
            ),
            path=self.required_scalar(ViewerPayloadField.PATH, str, "a string"),
            components=self.required_mapping(ViewerPayloadField.COMPONENTS),
            axis_indices=self.required_typed_tuple(
                ViewerPayloadField.AXIS_INDICES, int
            ),
            aggregate_axis_indices=self.required_typed_tuple(
                ViewerPayloadField.AGGREGATE_AXIS_INDICES, int
            ),
            summary=ViewerPayloadSummary.from_wire_mapping(
                self.required_mapping(ViewerPayloadField.SUMMARY)
            ),
            array_values=self.required_sequence(ViewerPayloadField.ARRAY_VALUES),
            array_value_summary=ViewerArrayValueSummary.from_wire_mapping(
                self.optional_mapping(ViewerPayloadField.ARRAY_VALUE_SUMMARY)
            ),
            shape_payloads=self.required_mapping_tuple(
                ViewerPayloadField.SHAPE_PAYLOADS
            ),
        )

    def layer_payloads(
        self,
        *,
        payload_record_type: type[ViewerWindowPayloadRecord],
    ) -> ViewerWindowLayerPayloads:
        """Decode one layer payload bundle entry."""
        header = self.layer_descriptor()
        payload_records = self.required_sequence(ViewerLayerField.PAYLOADS)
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
        return ViewerWindowLayerState(
            route_key=header.route_key,
            title=header.title,
            mounted=header.mounted,
            item_count=header.item_count,
            producer_identities=header.producer_identities,
            data_types=self.required_typed_tuple(
                ViewerLayerField.DATA_TYPES, str
            ),
            component_values=self.required_mapping_tuple(
                ViewerLayerField.COMPONENT_VALUES
            ),
            component_value_count=self.optional_typed(
                ViewerLayerField.COMPONENT_VALUE_COUNT,
                int,
                default=self.sequence_length(ViewerLayerField.COMPONENT_VALUES),
            ),
            component_values_truncated=self.optional_typed(
                ViewerLayerField.COMPONENT_VALUES_TRUNCATED, bool
            )
            or False,
            payload_summaries=tuple(
                ViewerPayloadSummary.from_wire_mapping(summary)
                for summary in self.required_mapping_tuple(
                    ViewerLayerField.PAYLOAD_SUMMARIES
                )
            ),
            payload_summary_count=self.optional_typed(
                ViewerLayerField.PAYLOAD_SUMMARY_COUNT,
                int,
                default=self.sequence_length(ViewerLayerField.PAYLOAD_SUMMARIES),
            ),
            payload_summaries_truncated=self.optional_typed(
                ViewerLayerField.PAYLOAD_SUMMARIES_TRUNCATED, bool
            )
            or False,
            axis_labels=header.axis_labels,
            stack_axes=header.stack_axes,
            axis_offsets=self.required_typed_tuple(
                ViewerLayerField.AXIS_OFFSETS, int
            ),
            scalar_labels=self.required_typed_tuple(
                ViewerLayerField.SCALAR_LABELS, str
            ),
            labels=self.required_mapping(ViewerLayerField.LABELS),
            axis_component_values=self.required_mapping(
                ViewerLayerField.AXIS_COMPONENT_VALUES
            ),
            routed_component_values=self.required_mapping(
                ViewerLayerField.ROUTED_COMPONENT_VALUES
            ),
            routed_component_coordinates=tuple(
                self.required_sequence_tuple(
                    ViewerLayerField.ROUTED_COMPONENT_COORDINATES
                )
            ),
            data_shape=self.required_typed_tuple(
                ViewerLayerField.DATA_SHAPE, int
            ),
            native_transform=ViewerNativeLayerTransform.from_wire_mapping(
                self.required_mapping(ViewerLayerField.NATIVE_TRANSFORM)
            ),
            native_intensity=(
                None
                if self.payload[ViewerLayerField.NATIVE_INTENSITY.value] is None
                else ViewerNativeImageIntensityPresentation.from_wire_mapping(
                    self.required_mapping(ViewerLayerField.NATIVE_INTENSITY)
                )
            ),
            visible=self.required_scalar(
                ViewerLayerField.VISIBLE, bool, "a boolean"
            ),
            selected=self.required_scalar(
                ViewerLayerField.SELECTED, bool, "a boolean"
            ),
            feature_row_count=self.optional_typed(
                ViewerLayerField.FEATURE_ROW_COUNT, int
            )
            or 0,
            selected_data_indices=self.optional_typed_tuple(
                ViewerLayerField.SELECTED_DATA_INDICES, int
            ),
            pending_update=header.pending_update,
        )
