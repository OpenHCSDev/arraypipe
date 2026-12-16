from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Annotated, ClassVar, List, Optional, Union

from arraypipe.application import ACTIVE_APPLICATION_ZMQ_CONFIG
from arraypipe.axes.axis_declarations import Axis, AxisFamily, AxisRole
from arraypipe.axes.declared_axes import DECLARED_AXES_FIELD, DeclaredAxes, DeclaredAxis
from arraypipe.axes.viewer_display import ViewerSlotFamily
from arraypipe.config.config_sections import GlobalConfigSection
from arraypipe.config.streaming_config_declarations import ViewerFamily
from arraypipe.config.streaming_config_factory import (
    StreamingViewerRuntimeConfig,
    StreamingViewerSurface,
    ViewerProcessLaunchConfig,
)
from arraypipe.config.zmq_config import CheckoutZMQConfig
from metaclass_registry import REPLACES_REGISTERED_ATTRIBUTE, AutoRegisterMeta
from objectstate import DataclassFieldAccess, abbreviation, get_base_type_for_lazy
from objectstate.lazy_factory import (
    LazyDataclass,
    get_inherited_field_names,
    rebuild_with_none_defaults,
)
from polystore.streaming.viewer_transport import (
    ViewerDisplayConfigABC,
    ViewerStreamSourceIdentity,
)
from python_introspect import (
    AnnotatedDataclassValidationMixin,
    DeclaredDisplayLabel,
    Enableable,
    FieldLabel,
    RegisteredClassChoices,
    dataclass_from_mapping,
)
from python_introspect.enableable import EnableableMeta
from python_introspect.validation import overlay_non_none_dataclass
from zmqruntime.config import NonBlankString, TcpPort, TransportMode, ZMQConfig
from zmqruntime.transport import get_default_transport_mode
from zmqruntime.viewer_protocol import ViewerTransportEndpoint, ViewerWireValue

from arraypipe.registry import KeyedAutoRegistry
import ast
import logging
from abc import ABC
from typing import Set


logger = logging.getLogger(__name__)

PartitionFilterValue = Union[List[str], str, int]


def _active_partition_axis() -> type[Axis]:
    """Return the active domain's partition axis, or base ``Axis`` when none is active."""
    family = AxisFamily.active_or_none()
    return Axis if family is None else family.partition_axis()


def _identity_key(value: object) -> str:
    """Normalize a partition value for matching without replacing its source identity."""
    return str(value).casefold()


class PartitionFilter(ABC, metaclass=AutoRegisterMeta):
    """One decoded partition filter; the configured value's type picks the member."""

    __registry_key__ = "spelled_as"
    __skip_if_no_key__ = True
    __registry__: ClassVar[dict[type, type[PartitionFilter]]] = {}

    spelled_as: ClassVar[type | None] = None

    @classmethod
    def decode(cls, value: PartitionFilterValue) -> PartitionFilter:
        member = cls.__registry__.get(type(value))
        if member is None:
            raise ValueError(f"Unsupported partition filter type: {type(value)}")
        return member.from_value(value)

    @classmethod
    @abstractmethod
    def from_value(cls, value: PartitionFilterValue) -> PartitionFilter:
        """Decode one configured value of this member's spelling."""

    @abstractmethod
    def matches(self, available_values: Sequence[str], *, strict: bool) -> Set[str]:
        """The available values this filter names (the mode is not applied)."""


@dataclass(frozen=True)
class PartitionValueList(PartitionFilter):
    """Exact partition values, matched case-insensitively."""

    spelled_as: ClassVar[type] = list

    values: tuple[str, ...]

    @classmethod
    def from_value(cls, value: list) -> PartitionValueList:
        return cls(tuple(value))

    def matches(self, available_values: Sequence[str], *, strict: bool) -> Set[str]:
        available_keys = {_identity_key(value) for value in available_values}
        unknown = [value for value in self.values if _identity_key(value) not in available_keys]
        if unknown and strict:
            raise ValueError(
                f"Invalid partition values specified: {unknown}. "
                f"Available partition values: {sorted(set(available_values))}"
            )
        if unknown:
            logger.warning(f"Ignoring unknown partition values in filter: {unknown}")
        requested = {_identity_key(value) for value in self.values}
        return {value for value in available_values if _identity_key(value) in requested}


@dataclass(frozen=True)
class LeadingPartitionCount(PartitionFilter):
    """The first N available partition values; zero selects none."""

    spelled_as: ClassVar[type] = int

    count: int

    @classmethod
    def from_value(cls, value: int) -> LeadingPartitionCount:
        if value < 0:
            raise ValueError(f"Max count must be non-negative, got: {value}")
        return cls(value)

    def matches(self, available_values: Sequence[str], *, strict: bool) -> Set[str]:
        if self.count > len(available_values):
            raise ValueError(
                f"Requested {self.count} partition values but only "
                f"{len(available_values)} available"
            )
        return set(available_values[: self.count])


@dataclass(frozen=True)
class PartitionPattern(PartitionFilter):
    """Text: one value, ``a,b``, ``row:A``, ``col:01-06`` or an ``A01:A12`` range.

    A text that spells a list literal or a count decodes to that member.
    """

    spelled_as: ClassVar[type] = str

    COMMA_SEPARATOR: ClassVar[str] = ","
    RANGE_SEPARATOR: ClassVar[str] = ":"
    ROW_PREFIX: ClassVar[str] = "row:"
    COL_PREFIX: ClassVar[str] = "col:"

    pattern: str

    @classmethod
    def from_value(cls, value: str) -> PartitionFilter:
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                return PartitionValueList.from_value(ast.literal_eval(stripped))
            except (ValueError, SyntaxError):
                pass
        if stripped.isdigit():
            return LeadingPartitionCount.from_value(int(stripped))
        return cls(stripped)

    def matches(self, available_values: Sequence[str], *, strict: bool) -> Set[str]:
        pattern = self.pattern
        if self.COMMA_SEPARATOR in pattern:
            return {value.strip() for value in pattern.split(self.COMMA_SEPARATOR)}
        if pattern.startswith(self.ROW_PREFIX):
            return self._row(pattern[len(self.ROW_PREFIX) :].strip(), available_values)
        if pattern.startswith(self.COL_PREFIX):
            return self._column(pattern[len(self.COL_PREFIX) :].strip(), available_values)
        if self.RANGE_SEPARATOR in pattern:
            return self._range(pattern, available_values)
        return {pattern}

    @staticmethod
    def _row(row: str, available_values: Sequence[str]) -> Set[str]:
        """Expand row pattern via the active domain's partition axis."""
        return _active_partition_axis().match_row_values(row, available_values)

    @staticmethod
    def _column(col_spec: str, available_values: Sequence[str]) -> Set[str]:
        """Expand column pattern via the active domain's partition axis."""
        if "-" in col_spec:
            start_col, end_col = map(int, col_spec.split("-"))
            col_range = set(range(start_col, end_col + 1))
        else:
            col_range = {int(col_spec)}
        return _active_partition_axis().match_column_values(col_range, available_values)

    def _range(self, pattern: str, available_values: Sequence[str]) -> Set[str]:
        """Expand an inclusive range over the ordered available values."""
        start_value, end_value = map(str.strip, pattern.split(self.RANGE_SEPARATOR))
        ordered = list(available_values)
        try:
            start_idx, end_idx = ordered.index(start_value), ordered.index(end_value)
        except ValueError as e:
            raise ValueError(
                f"Range pattern '{pattern}' contains values not in available values: {e}"
            )
        start_idx, end_idx = sorted([start_idx, end_idx])
        return set(ordered[start_idx : end_idx + 1])


def resolve_partition_filter_with_mode(
    partition_filter: PartitionFilterValue,
    partition_filter_mode: type[PartitionFilterMode],
    available_values: List[str],
) -> List[str]:
    """The available values the filter and its mode select, in available order.

    Raises ValueError for values the dataset lacks (include mode only), counts
    beyond the available values, and malformed patterns.
    """
    matched_keys = {
        _identity_key(value)
        for value in PartitionFilter.decode(partition_filter).matches(
            available_values,
            strict=partition_filter_mode.keeps_matches,
        )
    }
    result = [
        value
        for value in available_values
        if (_identity_key(value) in matched_keys) is partition_filter_mode.keeps_matches
    ]
    logger.debug(
        "Partition filter %r (%s) over %s selects %s",
        partition_filter,
        partition_filter_mode.name,
        available_values,
        result,
    )
    return result



def inherit_fields_as_none(cls: type) -> type:
    """Rebuild a section dataclass with inherited fields defaulted to ``None`` once at definition time."""

    inherited_fields = get_inherited_field_names(cls)
    if not inherited_fields:
        return cls
    return rebuild_with_none_defaults(cls, inherited_fields)


class StreamingConfigMeta(EnableableMeta, AutoRegisterMeta):
    """Metaclass for enableable streaming configs registered by viewer family.

    Steps, forms and the compiler hold the lazy form of a streaming config, so
    the lazy form is the registered type for its viewer: it declares that it
    takes the key from the config it was generated from. The lazy form of a
    config that is not registered (the abstract root) replaces nothing.
    """

    def __new__(mcs, name, bases, attrs, **class_kwargs):
        if LazyDataclass in bases:
            generated_from = bases[0]
            registry = getattr(generated_from, "__registry__", {})
            if any(registered is generated_from for registered in dict.values(registry)):
                attrs = {**attrs, REPLACES_REGISTERED_ATTRIBUTE: generated_from}
        return super().__new__(mcs, name, bases, attrs, **class_kwargs)


class PartitionFilterMode(KeyedAutoRegistry, registry_key="name"):
    """Whether a partition filter selects the values to include or to exclude.

    Each mode is a subclass carrying what it does; ``name`` is its spelling in
    forms and on the wire.
    """

    __registry__: ClassVar[dict[str, type[PartitionFilterMode]]] = {}

    name: ClassVar[str | None]
    preview_prefix: ClassVar[str]
    """This mode's compact operator in a filter preview."""
    keeps_matches: ClassVar[bool]
    """Matched values are the selection (include), not its complement."""


class IncludePartitions(PartitionFilterMode):
    name = "include"
    preview_prefix = "+"
    keeps_matches = True


class ExcludePartitions(PartitionFilterMode):
    name = "exclude"
    preview_prefix = "-"
    keeps_matches = False


class AxisRoleModeDisplayConfig(ViewerDisplayConfigABC):
    """Viewer display config with one slot field per axis role.

    Each mode field names its role in ``metadata["axis_role"]``. An axis takes
    the slot of the first mode field whose role it carries, else the slot its
    viewer's slot family gives its roles. The config streams the active
    family's axis declarations, so the viewer never consults its own family.
    """

    @classmethod
    def role_mode_fields(cls) -> tuple[tuple[type[AxisRole], str], ...]:
        return tuple(
            (declared.metadata["axis_role"], declared.name)
            for declared in fields(cls)
            if "axis_role" in declared.metadata
        )

    @property
    def COMPONENT_ORDER(self) -> tuple[str, ...]:
        return AxisFamily.active().names()

    def slot_for_axis(self, axis: type[Axis]) -> str:
        for role, field_name in self.role_mode_fields():
            if issubclass(axis, role):
                return getattr(self, field_name).value
        return self.slot_family.slot_for(DeclaredAxis.of(axis)).wire_value

    def component_modes(self) -> dict[str, str]:
        """The slot of every axis of the active family, by axis name."""

        return {axis.name: self.slot_for_axis(axis) for axis in AxisFamily.active().axes}

    def display_payload_extra(self) -> dict[str, ViewerWireValue]:
        """Stream the axis declarations and this viewer's settings."""

        return {
            DECLARED_AXES_FIELD: DeclaredAxes.of(AxisFamily.active().axes).to_wire(),
            **self.settings_wire_mapping(),
        }


def role_slot_field(
    slot_family: type[ViewerSlotFamily],
    slot_choices: type[Enum],
    role: type[AxisRole],
    description: str,
):
    """One per-role slot field whose default is the slot family's slot for the role."""

    return field(
        default=slot_choices(slot_family.slot_for_roles((role,)).wire_value),
        metadata={"axis_role": role, "description": description},
    )


def active_partition_display_name() -> str:
    """Return the active axis family's user-facing partition term."""
    family = AxisFamily.active_or_none()
    return (
        AxisFamily.partition_display_name
        if family is None
        else family.partition_display_name
    )


@dataclass(frozen=True, slots=True)
class PartitionTermFieldLabel(FieldLabel):
    """Field label template substituting ``{term}`` with the active partition noun."""

    def resolve(self) -> str:
        return self.text.format(term=active_partition_display_name())


class ShowUnfilteredPreviewMixin:
    """Show the config preview label even when ``partition_filter`` is ``None``."""

    def unfiltered_preview_label(self, label: str) -> str | None:
        return label


@abbreviation("pfc")
@dataclass(frozen=True)
class PartitionFilterConfig(
    AnnotatedDataclassValidationMixin,
    DeclaredDisplayLabel,
    GlobalConfigSection,
):
    """Base execution-domain filter inherited by specialized partition policies.

    At pipeline scope this constrains which partition values compile and execute. Nominal
    subclasses reuse the same selection for their own narrower behavior, such
    as main-flow persistence, step checkpoints, or viewer emission.
    """

    global_config_options: ClassVar[Mapping[str, object]] = {
        "preview_label": "FILT",
        "inherit_as_none": False,
    }

    @classmethod
    def declared_display_label(cls) -> str | None:
        if (get_base_type_for_lazy(cls) or cls) is PartitionFilterConfig:
            return f"{active_partition_display_name()} Filter Config"
        return None

    def unfiltered_preview_label(self, label: str) -> str | None:
        """Return preview text when ``partition_filter`` is ``None``."""
        return None

    @property
    def has_partition_filter(self) -> bool:
        """Whether this config constrains partition values."""
        return self.partition_filter is not None

    def resolve_values(self, available_values: Sequence[str]) -> list[str]:
        """Resolve this config's filter and mode against ``available_values``."""
        if self.partition_filter is None:
            return list(available_values)
        return resolve_partition_filter_with_mode(
            self.partition_filter,
            self.partition_filter_mode,
            list(available_values),
        )

    partition_filter: Annotated[
        Optional[Union[List[str], str, int]],
        abbreviation(""),
        PartitionTermFieldLabel("{term} Filter"),
    ] = None
    """Selection matched against the dataset's ordered partition values.

    Use a list for exact IDs; a string for one ID, comma-separated IDs,
    ``row:A``, ``col:01-06``, or an inclusive ``A01:A12`` range; or a
    non-negative integer for the first N available values. ``None`` bypasses
    filtering. Zero matches no values, so include mode selects none and exclude
    mode selects all.
    """

    partition_filter_mode: Annotated[
        type[PartitionFilterMode],
        abbreviation("filter_mode"),
        RegisteredClassChoices(PartitionFilterMode),
        PartitionTermFieldLabel("{term} Filter Mode"),
    ] = IncludePartitions
    """Apply ``partition_filter`` as the values to include or the values to exclude.

    Include mode rejects unknown explicit values. Exclude mode ignores unknown
    explicit values and preserves every unmatched available value.
    """

    @classmethod
    def active_fields_on(
        cls,
        step: object,
    ) -> tuple[tuple[str, PartitionFilterConfig], ...]:
        """Return named partition-filter configs on ``step`` that declare a filter."""
        return tuple(
            (field_name, config)
            for field_name, config in vars(step).items()
            if isinstance(config, cls) and config.has_partition_filter
        )

    @classmethod
    def partition_filter_inheritance_branch(cls) -> type[PartitionFilterConfig]:
        """Return the nominal MRO branch that may supply inherited filters."""
        return cls

    @classmethod
    def accepts_partition_filter_provenance(cls, source_type: type) -> bool:
        """Return whether an inherited filter belongs to this policy branch."""
        config_type = get_base_type_for_lazy(cls) or cls
        source_base = get_base_type_for_lazy(source_type) or source_type
        branch_type = cls.partition_filter_inheritance_branch()
        branch_base = get_base_type_for_lazy(branch_type) or branch_type
        return (
            issubclass(source_base, config_type)
            or source_base in branch_base.mro()
        )


@abbreviation("step_pf")
@inherit_fields_as_none
@dataclass(frozen=True)
class StepPartitionFilterConfig(PartitionFilterConfig):
    """Step-policy filter inheriting the broader pipeline execution domain."""

    global_config_options: ClassVar[Mapping[str, object]] = {
        "always_viewable_fields": ["partition_filter"],
        "inherit_as_none": False,
    }

    @classmethod
    def declared_display_label(cls) -> str | None:
        if (get_base_type_for_lazy(cls) or cls) is StepPartitionFilterConfig:
            return f"Step {active_partition_display_name()} Filter Config"
        return None


@abbreviation("stream")
@inherit_fields_as_none
@dataclass(frozen=True)
class StreamingDefaults(Enableable, StepPartitionFilterConfig):
    """Default configuration for streaming to visualizers.

    An unset viewer partition filter inherits the broader scope. A viewer override
    can narrow emission, but it cannot undo loading or processing already chosen
    by the pipeline execution-domain filter.

    The 'persistent' field is conditionally shown in list item previews via
    always_viewable_fields. Since this config is Enableable, the persistent field
    will only appear when enabled=True. This means disabled streaming configs won't
    clutter the preview with persistence info, but enabled ones will show whether
    the viewer persists after pipeline completion.
    """

    global_config_options: ClassVar[Mapping[str, object]] = {
        "always_viewable_fields": ["partition_filter"],
        "inherit_as_none": False,
    }

    persistent: Annotated[bool, abbreviation("persist")] = True
    """Keep the managed viewer open after the pipeline stops sending data."""

    host: Annotated[NonBlankString, abbreviation("host")] = "localhost"
    """Viewer host used by the selected transport.

    Use ``localhost`` for a viewer on this machine. A remote host requires TCP;
    IPC transports remain local regardless of this value.
    """

    listen_host: Annotated[NonBlankString, abbreviation("listen")] = "127.0.0.1"
    """Interface for a locally launched viewer's TCP data and control sockets.

    The default keeps managed viewers local. Set an explicit interface or
    ``*`` to permit remote clients. This does not change the connection host
    above, rebind an externally owned viewer, or affect IPC transport.
    """

    transport_mode: Annotated[TransportMode, abbreviation("transport")] = (
        get_default_transport_mode()
    )
    """Transport used for viewer data and control messages.

    The platform default is TCP on Windows and IPC on Unix-like systems. Choose
    TCP for remote viewers; IPC is local-only.
    """

    enabled: Annotated[bool, abbreviation("enabled")] = False
    """Emit this step's eligible outputs to the configured viewer when enabled."""

    scope_accent_color: Annotated[Optional[str], abbreviation("accent")] = field(
        default=None,
        metadata={"ui_hidden": True},
    )
    """Exact owner-projected scope accent used to frame a managed viewer."""


@abbreviation("stream_cfg")
@inherit_fields_as_none
@dataclass(frozen=True)
class StreamingConfig(
    ShowUnfilteredPreviewMixin,
    StreamingDefaults,
    metaclass=StreamingConfigMeta,
):
    """Abstract base configuration for streaming to visualizers.

    Uses multiple inheritance from StepPartitionFilterConfig and StreamingDefaults.
    Inherited fields (persistent, host, port, transport_mode) are automatically set to None
    by inherit_fields_as_none, enabling polymorphic access without
    type-specific attribute names.
    """

    global_config_options: ClassVar[Mapping[str, object]] = {
        "ui_hidden": True,
        "inherit_as_none": False,
    }

    __registry__: ClassVar[dict[type[ViewerFamily], type[StreamingConfig]]]
    __registry_key__ = "viewer_family"
    viewer_family: ClassVar[type[ViewerFamily]]

    @property
    @abstractmethod
    def port(self) -> TcpPort:
        """Port for streaming communication. Each streamer type has its own default."""

    @classmethod
    def display_config_base(cls) -> type[ViewerDisplayConfigABC]:
        """Return the concrete ViewerDisplayConfigABC dataclass mixed into this streaming config."""
        for base in cls.__mro__:
            if base in (cls, ViewerDisplayConfigABC):
                continue
            if issubclass(base, ViewerDisplayConfigABC) and is_dataclass(base):
                return base
        raise TypeError(
            f"{cls.__name__} does not inherit a concrete ViewerDisplayConfigABC dataclass."
        )

    def with_display_config(
        self,
        display: ViewerDisplayConfigABC | Mapping[str, object],
    ):
        """Overlay the original display declaration on its matching viewer config."""
        if isinstance(display, Mapping):
            display = dataclass_from_mapping(type(self).display_config_base(), display)
        if not isinstance(self, type(display)):
            raise TypeError("Display config must belong to the selected viewer config.")
        return overlay_non_none_dataclass(self, display)

    @classmethod
    def port_from_config(cls, config) -> Optional[int]:
        """Read this streaming config type's port from an ObjectState-backed config."""
        streaming_config = DataclassFieldAccess.raw_value(
            config,
            cls.viewer_family.config_key,
        )
        if streaming_config is None:
            return None
        return streaming_config.port

    def viewer_runtime_config(
        self,
        transport_config: CheckoutZMQConfig = ACTIVE_APPLICATION_ZMQ_CONFIG,
    ) -> StreamingViewerRuntimeConfig:
        """Project transport, lifetime, and process-launch settings for this viewer."""
        return StreamingViewerRuntimeConfig(
            transport_endpoint=ViewerTransportEndpoint(
                port=self.port,
                host=self.host,
                transport_mode=self.transport_mode,
            ),
            transport_config=transport_config.resolved(),
            persistent=self.persistent,
            display_enabled=self.enabled,
            viewer_family=self.viewer_family,
            scope_accent_color=self.scope_accent_color,
            process_launch=self.viewer_process_launch_config(),
        )

    def viewer_process_launch_config(self) -> ViewerProcessLaunchConfig:
        """Return process-launch settings owned by this viewer declaration."""
        return ViewerProcessLaunchConfig(listen_host=self.listen_host)

    def viewer_surface(
        self,
        source: ViewerStreamSourceIdentity,
        transport_config: ZMQConfig = ACTIVE_APPLICATION_ZMQ_CONFIG,
    ) -> StreamingViewerSurface:
        """Return viewer transport/display/source surface for this source identity."""
        return StreamingViewerSurface(
            runtime_config=self.viewer_runtime_config(transport_config),
            display_config=self,
            source=source,
        )

    def streaming_viewer_surface(
        self,
        context,
    ) -> StreamingViewerSurface:
        """Return viewer transport/display/source surface for a processing context."""
        source = ViewerStreamSourceIdentity(
            source_handler=context.source_handler,
            dataset_root=context.dataset_root,
        )
        return self.viewer_surface(source, context.transport_config)

    @classmethod
    def supported_config_keys(cls) -> tuple[str, ...]:
        """Registered ObjectState field keys for streaming configs."""
        return tuple(
            ViewerFamily.named(viewer_type).config_key
            for viewer_type in cls.supported_viewer_types()
        )

    @classmethod
    def default_config_key(cls) -> str:
        """Default registered streaming config key (prefers ViewerFamily.is_default_viewer)."""
        keys = cls.supported_config_keys()
        if not keys:
            raise LookupError("No StreamingConfig subclasses are registered.")
        for key in keys:
            if ViewerFamily.for_config_key(key).is_default_viewer:
                return key
        return keys[0]

    @classmethod
    def supported_viewer_types(cls) -> tuple[Enum, ...]:
        """Boundary names of the viewers that have a streaming config."""

        return tuple(
            viewer_type
            for viewer_type in ViewerFamily.viewer_type_enum()
            if ViewerFamily.named(viewer_type) in cls.__registry__
        )

    @classmethod
    def config_type_for_viewer(
        cls,
        viewer_type: Enum,
    ) -> type[StreamingConfig]:
        """Return the registered config declaration for one viewer."""

        return cls.__registry__[ViewerFamily.named(viewer_type)]

    @classmethod
    def config_type_for_key(cls, config_key: str) -> type[StreamingConfig]:
        """Return the registered streaming config type for an ObjectState field key."""
        return cls.__registry__[ViewerFamily.for_config_key(config_key)]

    @classmethod
    def display_name_for_config_key(cls, config_key: str) -> str:
        """Return viewer display text for an ObjectState streaming config field key."""
        return ViewerFamily.for_config_key(config_key).display_name
