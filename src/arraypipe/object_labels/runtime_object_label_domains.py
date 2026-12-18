"""Nominal runtime object label domains semantics."""

from __future__ import annotations

from arraypipe.object_labels.label_declarations import ObjectLabelRepresentation
from arraypipe.object_labels.label_measurement_contracts import (
    LabelAxisKeyT,
    LabelDomainAxisKeyProvider,
    LabelLocationPlaneProvider,
    LabelValueT,
)
from arraypipe.object_labels.object_label_domain_strategies import ObjectLabelIdDomainStrategy
from arraypipe.payload.runtime_plane_projection import (
    NoPlaneAxis,
    RuntimePlaneAxisValueProjection,
    RuntimeSlicePlaneAxis,
)
from arraypipe.payload.runtime_tabular_values import MeasurementObjectRowIdentity
from arraypipe.registry import BoundNominalTypeKeyedRegistry
from arraypipe.source.source_image_provenance import SourceImageProvenance
from arraypipe.source.source_spatial_domain_adapters import SourceSpatialDomainAdapter

from abc import ABC
from abc import abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from metaclass_registry import AutoRegisterMeta
from typing import Any
from typing import ClassVar

from arraypipe.registry import KeyedAutoRegistry
from arraypipe.source.source_provenance_requirements import SourcePlaneIndexedProvenanceExpansion
from arraypipe.payload import runtime_image_values


DeclaredObjectIds = tuple[int, ...] | list[int] | None


class ObjectLabelDomainScope(KeyedAutoRegistry, registry_key="name"):
    """How declared object-label IDs apply across dense label planes.

    Each scope is a subclass, registered by ``name`` and bound to one label
    payload instance for plane-domain and measurement projections.
    """

    labels: Any
    __registry__: ClassVar[dict[str, type[ObjectLabelDomainScope]]] = {}

    name: ClassVar[str | None]
    ids_per_plane: ClassVar[bool]
    """Each label plane declares its own object IDs."""

    def __init__(self, labels: Any) -> None:
        self.labels = labels

    @staticmethod
    def require_member(value: object) -> type[ObjectLabelDomainScope]:
        """Return ``value`` when it is an object-label domain scope."""
        if isinstance(value, type) and issubclass(value, ObjectLabelDomainScope):
            return value
        raise ValueError(f"{value!r} is not an object-label domain scope.")

    @staticmethod
    def common(scopes: Any) -> type[ObjectLabelDomainScope]:
        """Return the one scope declared by every merged label value."""
        unique_scopes = tuple(dict.fromkeys(scopes))
        if len(unique_scopes) == 1:
            return unique_scopes[0]
        raise ValueError(
            "Cannot merge object-label values with different domain scopes: "
            f"{unique_scopes!r}."
        )

    @classmethod
    @abstractmethod
    def validate_declared_domain(cls, domain: ObjectLabelDomain) -> None:
        """Reject declared IDs that do not fit this scope."""

    @abstractmethod
    def plane_domains(
        self,
        *,
        domain: ObjectLabelDomain,
    ) -> tuple[tuple[int, ...], ...]:
        """Return the object-id domain attached to each dense measurement plane."""

    @classmethod
    @abstractmethod
    def measurement_object_row_identity(
        cls,
        declared_identity: MeasurementObjectRowIdentity,
    ) -> MeasurementObjectRowIdentity:
        """Return object-row identity after applying label-domain semantics."""

    @classmethod
    @abstractmethod
    def present_ids_domain_declaration(
        cls,
        source: ObjectLabelValue,
    ) -> ObjectLabelDomainDeclaration:
        """Return a present-IDs declaration carrying this scope's required context."""

    @abstractmethod
    def measurement_projection(
        self,
        projector: RuntimePlaneAxisProjector,
    ) -> RuntimePlaneAxisValueProjection:
        """Resolve the runtime row projection represented by label semantics."""

    @abstractmethod
    def projected_for(
        self,
        projection: RuntimePlaneAxisValueProjection,
    ) -> ProjectedObjectLabelDomainScope:
        """Bind measurement-axis and plane projection operations to one projection."""

    def for_projector(
        self,
        projector: RuntimePlaneAxisProjector,
    ) -> ProjectedObjectLabelDomainScope:
        """Resolve and bind the runtime row projection represented by label semantics."""
        return self.projected_for(self.measurement_projection(projector))

    @abstractmethod
    def declared_measurement_planes(self) -> tuple[ObjectLabelValue, ...]:
        """Project labels through their own declared plane-domain semantics."""

    def declared_measurement_axis_values(self) -> tuple[int, ...]:
        """Return local row-axis values for every declared measurement plane."""
        return tuple(range(len(self.declared_measurement_planes())))

    @abstractmethod
    def measurement_reference_source_provenance(self) -> SourceImageProvenance:
        """Return source lineage in this domain's image-reference topology."""

    @classmethod
    @abstractmethod
    def value_plane_axis(
        cls,
        plane_axis: type[RuntimePlaneAxis],
    ) -> type[RuntimePlaneAxis]:
        """Return the plane axis valid for this declared domain scope."""

    @abstractmethod
    def value_projection(self) -> RuntimePlaneAxisValueProjection | None:
        """Return the exact runtime plane projection declared by a label value."""

    @classmethod
    def projected_label_plane_domain(
        cls,
        domain: ObjectLabelDomain,
        plane_index: int,
    ) -> ObjectLabelDomain:
        """Return the payload-domain object IDs carried by one selected plane."""
        plane_domain = domain.project_planes((plane_index,))
        return ObjectLabelDomain.declared(
            scope=PayloadLabelScope,
            declared_object_count=plane_domain.declared_object_count,
            declared_object_ids=plane_domain.declared_object_ids,
        )

    @classmethod
    def rebuild_domain_from_plane(cls, owner: ObjectLabelDomain) -> ObjectLabelDomain:
        """Rebuild a plane-scoped domain under this target scope."""
        return ObjectLabelDomain(
            declared_object_count=owner.declared_object_count,
            declared_object_ids=owner.declared_object_ids,
            declared_object_id_domains=owner.declared_object_id_domains,
            scope=cls,
        )

    @classmethod
    def for_ids_per_plane_with_scope(cls, normalized_scope, owner: ObjectLabelDomain) -> ObjectLabelDomain:
        """Answer ids_per_plane branch for ObjectLabelDomain.with_scope."""
        return normalized_scope.rebuild_domain_from_plane(owner)

    @classmethod
    def for_ids_per_plane_normalize_object_label_metadata(
        cls, owner: Any, value_label: str
    ) -> None:
        """Answer ids_per_plane branch for ObjectLabelValue.normalize_object_label_metadata."""
        owner.plane_axis.require_leading_data(
            f"{value_label} plane-scoped labels require a declared plane axis."
        )
        declared_domains = owner.domain.declared_object_id_domains
        owner.variant_data.validate_plane_count(len(declared_domains), value_label)

    @classmethod
    def _validate_reference_image_plane_axis(cls, label_payload: Any) -> None:
        label_payload.plane_axis.require_leading_data(
            f"Object-label reference alignment has no behavior declared for scope={cls!r}, plane_axis={label_payload.plane_axis!r}."
        )

    @classmethod
    def for_ids_per_plane_object_label_reference_image(
        cls,
        label_payload: Any,
        request: Any,
        measurement_image_source_spatial_adapter: Any,
    ) -> Any:
        """Answer ids_per_plane branch for MeasurementImageLabelAlignmentRequest.object_label_reference_image."""
        cls._validate_reference_image_plane_axis(label_payload)
        label_domain_adapter = SourceSpatialDomainAdapter.for_value(label_payload)
        if label_domain_adapter is None:
            raise TypeError(
                f"Object-label reference alignment requires a SourceSpatialDomainAdapter for {type(label_payload).__name__}."
            )
        image_domain_adapter = measurement_image_source_spatial_adapter(request.image)
        if image_domain_adapter is None:
            raise TypeError(
                "Object-label reference alignment requires an image source domain adapter."
            )
        return request.image.with_pixels(
            label_domain_adapter.extract_source_array(
                request.image_array,
                spatial_axes_yx=image_domain_adapter.spatial_axes_yx,
            )
        )

    @classmethod
    def for_ids_per_plane_object_label_source_context_provenance(
        cls,
        label: Any,
        image: Any,
        label_provenance: SourceImageProvenance,
        image_provenance: SourceImageProvenance,
    ) -> SourceImageProvenance:
        """Answer ids_per_plane branch for object_label_source_context_provenance."""
        plane_count = label.declared_plane_count()
        if plane_count is None:
            raise ValueError(
                "Plane-scoped object-label source context requires a declared label-plane count."
            )
        if image_provenance.source_plane_count == 0:
            if plane_count == 1:
                image_provenance = runtime_image_values.ImagePayloadMetadata.compose(
                    (image,), mode=RuntimeSlicePlaneAxis
                ).source_provenance
            else:
                image_provenance = SourcePlaneIndexedProvenanceExpansion(
                    image_provenance, expected_plane_count=plane_count
                ).expanded()
        return image_provenance.with_missing_from(
            label_provenance
        ).with_common_scalar_identity_from_planes()

    @classmethod
    def for_ids_per_plane_with_measurement_labels(
        cls,
        owner: Any,
        variants: Any,
        object_label_validate_plane_count: Any,
    ) -> None:
        """Answer ids_per_plane branch for ObjectLabelValue.with_measurement_labels."""
        plane_count = owner.declared_plane_count()
        if plane_count is None:
            raise ValueError(
                "Plane-scoped object-label replacement has no declared plane count."
            )
        object_label_validate_plane_count(
            variants.labels,
            plane_count=plane_count,
            context="Object-label measurement replacement",
        )

    @classmethod
    def require_plane_scoped(cls, message: str) -> None:
        """Reject operations that require per-plane object-label domains."""
        del message

    def slice_aligned_image_execution_mode(
        self,
        default: Any,
        *,
        runtime_slice_count: Any = None,
    ) -> Any:
        """Choose image execution mode for slice-aligned label inputs."""
        del runtime_slice_count
        return default.for_plane_scoped_labels(self.labels.declared_plane_projection())

    @classmethod
    def alignment_plane_projections(cls, request: Any) -> Any:
        """Return (declared_projection, runtime_projection) for plane-scoped labels."""
        declared_projection = request.label_payload.declared_plane_projection()
        if declared_projection is None:
            raise ValueError(
                "Plane-scoped object labels require a declared local plane projection."
            )
        runtime_projection = request.alignment_runtime_projection()
        if runtime_projection is None:
            return None
        return declared_projection, runtime_projection

    @classmethod
    def collapse_singleton_alignment_image(
        cls,
        image: Any,
        slice_projector: Any,
    ) -> Any:
        """Collapse singleton alignment image stacks when payload-scoped."""
        del slice_projector
        return image

    @classmethod
    def validate_absent_build_plane_projection(cls) -> None:
        """Validate a producer omitting a plane projection against this scope."""
        raise ValueError(
            "Plane-scoped object-label output requires an exact plane projection."
        )

    @classmethod
    def accept_build_plane_projection(
        cls,
        plane_projection: RuntimePlaneAxisValueProjection,
    ) -> RuntimePlaneAxisValueProjection:
        """Validate a producer's declared plane projection against this scope."""
        return plane_projection

    @classmethod
    def declared_plane_count(cls, label_value: Any) -> int | None:
        """Return validated plane-scoped label cardinality."""
        declared_domains = label_value.domain.declared_object_id_domains
        if not declared_domains:
            raise ValueError(
                f"{type(label_value).__name__} declares plane-scoped labels without "
                "one object-ID domain per plane."
            )
        plane_count = len(declared_domains)
        label_value.variant_data.validate_plane_count(
            plane_count, type(label_value).__name__
        )
        return plane_count

    @classmethod
    def validate_source_alignment(cls, label_value: Any, label_name: str) -> None:
        """Validate source alignment for plane-scoped labels."""
        label_value._validate_plane_source_alignment(label_name)

    @classmethod
    def relationship_slice_count(cls, context: Any) -> int | None:
        """Return the plane count for plane-scoped label relationships."""
        plane_counts = tuple(
            labels.declared_plane_count()
            for labels in (context.parent_labels, context.child_labels)
        )
        if any(plane_count is None for plane_count in plane_counts):
            raise ValueError(
                "Plane-scoped object relationships require both endpoints to "
                "declare nominal label-plane stacks."
            )
        if len(set(plane_counts)) != 1:
            raise ValueError(
                "Plane-scoped object relationship endpoints must declare the same "
                f"plane count, got {plane_counts!r}."
            )
        return plane_counts[0]

    @classmethod
    def location_measurement_plane_domains(
        cls,
        rows: LabelLocationPlaneProvider[LabelValueT, ObjectLabelDomain],
        domain: ObjectLabelDomain,
    ) -> tuple[tuple[object, tuple[int, ...]], ...]:
        """Return plane-domain pairs supplied by the location-row contract."""
        return rows.plane_label_plane_domains(domain)

    @classmethod
    def label_domain_axis_key(
        cls,
        schema: LabelDomainAxisKeyProvider[LabelValueT, LabelAxisKeyT],
        label_payload: LabelValueT,
        *,
        axis_key: tuple[object, ...],
    ) -> LabelAxisKeyT:
        """Return the nominal axis key supplied by the measurement schema."""
        return schema.plane_label_domain_axis_key(label_payload, axis_key=axis_key)

    @classmethod
    def child_object_numbers_by_label_id(
        cls,
        rows: Any,
        child_spec: Any,
        *,
        slice_index: int,
        slice_count: int,
    ) -> Any:
        """Fetch object numbers per label ID for one slice or payload."""
        return rows.object_numbers_by_label_id(
            child_spec,
            slice_index=slice_index,
            slice_count=slice_count,
        )

    @classmethod
    def resolve_image_execution_mode(cls, default: Any) -> Any:
        """Resolve the image execution mode required by this label domain scope."""
        return default


class PayloadLabelScope(ObjectLabelDomainScope):
    """Declared IDs describe one indivisible label value."""

    name = "payload"
    ids_per_plane = False

    @classmethod
    def require_plane_scoped(cls, message: str) -> None:
        raise ValueError(message)

    def slice_aligned_image_execution_mode(
        self,
        default,
        *,
        runtime_slice_count=None,
    ):
        return default.for_payload_scoped_labels(runtime_slice_count)

    @classmethod
    def alignment_plane_projections(cls, request):
        del request
        return None

    @classmethod
    def collapse_singleton_alignment_image(
        cls,
        image,
        slice_projector,
    ):
        return slice_projector.value_for_singleton_slice(
            image,
            source_description="Payload-scoped object-label measurement image",
        )

    @classmethod
    def validate_absent_build_plane_projection(cls) -> None:
        return None

    @classmethod
    def accept_build_plane_projection(
        cls,
        plane_projection: RuntimePlaneAxisValueProjection,
    ) -> RuntimePlaneAxisValueProjection:
        del plane_projection
        raise ValueError(
            "Payload-scoped object-label output cannot declare a plane projection."
        )

    @classmethod
    def declared_plane_count(cls, label_value) -> int | None:
        del label_value
        return None

    @classmethod
    def validate_source_alignment(cls, label_value, label_name: str) -> None:
        del label_value, label_name

    @classmethod
    def projected_label_plane_domain(
        cls,
        domain: ObjectLabelDomain,
        plane_index: int,
    ) -> ObjectLabelDomain:
        del plane_index
        return domain

    @classmethod
    def relationship_slice_count(cls, context) -> int | None:
        del context
        return None

    @classmethod
    def location_measurement_plane_domains(
        cls,
        rows: LabelLocationPlaneProvider[LabelValueT, ObjectLabelDomain],
        domain: ObjectLabelDomain,
    ) -> tuple[tuple[object, tuple[int, ...]], ...]:
        object_ids = domain.explicit_id_domain()
        if object_ids is None:
            raise ValueError(
                "ObjectLocationMeasurementRows requires an explicit payload "
                "object-ID domain."
            )
        return ((rows.label_payload, object_ids),)

    @classmethod
    def label_domain_axis_key(
        cls,
        schema: LabelDomainAxisKeyProvider[LabelValueT, LabelAxisKeyT],
        label_payload: LabelValueT,
        *,
        axis_key: tuple[object, ...],
    ) -> LabelAxisKeyT:
        del label_payload, axis_key
        return schema.payload_label_domain_axis_key()

    @classmethod
    def child_object_numbers_by_label_id(
        cls,
        rows,
        child_spec,
        *,
        slice_index: int,
        slice_count: int,
    ):
        del slice_index, slice_count
        return rows.object_numbers_by_label_id(
            child_spec,
            slice_index=None,
            slice_count=None,
        )

    @classmethod
    def resolve_image_execution_mode(cls, default):
        return default.for_payload_scoped_labels(None)

    @classmethod
    def rebuild_domain_from_plane(cls, owner: ObjectLabelDomain) -> ObjectLabelDomain:
        if owner.declared_object_id_domains:
            declared_object_ids = tuple(
                sorted(
                    {
                        object_id
                        for domain in owner.declared_object_id_domains
                        for object_id in domain
                    }
                )
            )
            return ObjectLabelDomain(
                declared_object_count=owner.declared_object_count,
                declared_object_ids=declared_object_ids,
                scope=cls,
            )
        return super().rebuild_domain_from_plane(owner)

    @classmethod
    def validate_declared_domain(cls, domain: ObjectLabelDomain) -> None:
        if domain.declared_object_id_domains:
            raise ValueError(
                "Payload-scoped object-label domains cannot declare per-plane "
                "object-ID domains."
            )

    def plane_domains(
        self,
        *,
        domain: ObjectLabelDomain,
    ) -> tuple[tuple[int, ...], ...]:
        if domain.scope is not type(self):
            raise ValueError(
                "Payload object-label domain strategy requires a payload-scoped "
                f"declaration, got {domain.scope.name!r}."
            )
        if domain.declared_object_id_domains:
            raise ValueError(
                "Payload-scoped object labels cannot declare per-plane object-ID "
                "domains."
            )
        object_ids = domain.require_explicit_id_domain(
            context="Payload-scoped object labels"
        )
        return (object_ids,)

    @classmethod
    def measurement_object_row_identity(
        cls,
        declared_identity: MeasurementObjectRowIdentity,
    ) -> MeasurementObjectRowIdentity:
        """Keep the row identity declared for one indivisible payload."""
        return declared_identity

    @classmethod
    def present_ids_domain_declaration(
        cls,
        source: ObjectLabelValue,
    ) -> ObjectLabelDomainDeclaration:
        del source
        return PresentObjectLabelIdsDomainDeclaration()

    def present_domain(self) -> ObjectLabelDomain:
        object_ids = ObjectLabelIdDomainStrategy.for_value(self.labels).present_ids()
        return ObjectLabelDomain.declared(
            scope=type(self),
            declared_object_count=0 if not object_ids else None,
            declared_object_ids=object_ids,
        )

    def measurement_projection(
        self,
        projector: RuntimePlaneAxisProjector,
    ) -> RuntimePlaneAxisValueProjection:
        projection = RuntimePlaneAxisValueProjection.require_from_projector(
            projector,
            RuntimeSlicePlaneAxis,
        )
        return projection.require_single_plane_for_payload_measurement()

    def projected_for(
        self,
        projection: RuntimePlaneAxisValueProjection,
    ) -> ProjectedPayloadLabelScope:
        return ProjectedPayloadLabelScope(scope=self, projection=projection)

    def declared_measurement_planes(self) -> tuple[ObjectLabelValue, ...]:
        return (self.labels,)

    def measurement_reference_source_provenance(self) -> SourceImageProvenance:
        """Keep volume planes as contributors to one payload-scoped image."""

        return self.labels.source_provenance.with_runtime_planes_as_contributors()

    @classmethod
    def value_plane_axis(
        cls,
        plane_axis: type[RuntimePlaneAxis],
    ) -> type[RuntimePlaneAxis]:
        del plane_axis
        return NoPlaneAxis

    def value_projection(self) -> None:
        return None

    @classmethod
    def for_ids_per_plane_normalize_object_label_metadata(cls, owner, value_label: str) -> None:
        owner.plane_axis.require_unstacked(
            f"{value_label} payload-scoped labels cannot declare a plane axis."
        )

    @classmethod
    def _validate_reference_image_plane_axis(cls, label_payload: Any) -> None:
        del label_payload

    @classmethod
    def for_ids_per_plane_object_label_source_context_provenance(cls, label, image, label_provenance, image_provenance) -> SourceImageProvenance:
        merged = label_provenance.with_missing_from(image_provenance)
        if not (label_provenance.source_identity.addressable and label_provenance.source_plane_count == 0):
            return merged
        names = merged.source_image_names
        if len(names) > 1:
            unique_names = tuple(dict.fromkeys(names))
            names = unique_names if len(unique_names) == 1 else ()
        return SourceImageProvenance(source_path=merged.source_path, source_component_metadata=merged.source_component_metadata, source_image_names=names)

    @classmethod
    def for_ids_per_plane_with_measurement_labels(cls, owner, variants, object_label_validate_plane_count) -> None:
        pass

    @classmethod
    def for_ids_per_plane_with_scope(cls, normalized_scope, owner: ObjectLabelDomain) -> ObjectLabelDomain:
        return ObjectLabelDomain(declared_object_count=owner.declared_object_count, declared_object_ids=owner.declared_object_ids, declared_object_id_domains=owner.declared_object_id_domains, scope=normalized_scope)


class PlaneLabelScope(ObjectLabelDomainScope):
    """Declared IDs map exactly to the declared label-plane stack."""

    name = "plane"
    ids_per_plane = True

    @classmethod
    def validate_declared_domain(cls, domain: ObjectLabelDomain) -> None:
        if not domain.declared_object_id_domains:
            raise ValueError(
                "Plane-scoped object-label domains require one explicit object-ID "
                "domain per plane."
            )
        domain.require_no_payload_wide_ids()

    def plane_domains(
        self,
        *,
        domain: ObjectLabelDomain,
    ) -> tuple[tuple[int, ...], ...]:

        if domain.scope is not type(self):
            raise ValueError(
                "Plane object-label domain strategy requires a plane-scoped "
                f"declaration, got {domain.scope.name!r}."
            )
        return domain.for_domain_plane_domains(self.labels)

    @classmethod
    def measurement_object_row_identity(
        cls,
        declared_identity: MeasurementObjectRowIdentity,
    ) -> MeasurementObjectRowIdentity:
        """Use labels within the runtime-slice/object identity product."""
        del declared_identity
        return MeasurementObjectRowIdentity.LABEL_ID

    _project_plane_fn: ClassVar[Callable[..., Any] | None] = None
    _validate_plane_count_fn: ClassVar[Callable[..., None] | None] = None

    @classmethod
    def register_label_plane_operations(
        cls,
        *,
        project_plane: Callable[..., Any],
        validate_plane_count: Callable[..., None],
    ) -> None:
        cls._project_plane_fn = project_plane
        cls._validate_plane_count_fn = validate_plane_count

    @classmethod
    def present_ids_domain_declaration(
        cls,
        source: ObjectLabelValue,
    ) -> ObjectLabelDomainDeclaration:
        return PresentPlaneObjectLabelIdsDomainDeclaration(
            plane_projection=cls(source).value_projection(),
        )

    def present_domain(
        self,
        *,
        plane_projection: RuntimePlaneAxisValueProjection,
    ) -> ObjectLabelDomain:
        scope_cls = type(self)
        if scope_cls._project_plane_fn is None or scope_cls._validate_plane_count_fn is None:
            raise RuntimeError("PlaneLabelScope plane operations not registered.")
        _project_plane = scope_cls._project_plane_fn
        _validate_plane_count = scope_cls._validate_plane_count_fn

        _validate_plane_count(
            self.labels,
            plane_count=plane_projection.axis_size,
            context="Object-label present-domain declaration",
        )
        return ObjectLabelDomain.declared(
            scope=scope_cls,
            declared_object_id_domains=tuple(
                ObjectLabelIdDomainStrategy.for_value(plane).present_ids()
                for plane in (
                    _project_plane(self.labels, index, plane_count=plane_projection.axis_size)
                    for index in range(plane_projection.axis_size)
                )
            ),
        )

    def measurement_projection(
        self,
        projector: RuntimePlaneAxisProjector,
    ) -> RuntimePlaneAxisValueProjection:
        return RuntimePlaneAxisValueProjection.require_from_projector(
            projector,
            type(self).value_plane_axis(self.labels.plane_axis),
            self.labels.source_aliases,
        )

    def projected_for(
        self,
        projection: RuntimePlaneAxisValueProjection,
    ) -> ProjectedPlaneLabelScope:
        return ProjectedPlaneLabelScope(scope=self, projection=projection)

    def declared_measurement_planes(self) -> tuple[ObjectLabelValue, ...]:
        return self.projected_for(self.value_projection()).measurement_planes()

    def measurement_reference_source_provenance(self) -> SourceImageProvenance:
        """Preserve the projectable source planes declared by plane scope."""

        return self.labels.source_provenance

    @classmethod
    def value_plane_axis(
        cls,
        plane_axis: type[RuntimePlaneAxis],
    ) -> type[RuntimePlaneAxis]:
        plane_axis.require_leading_data(
            "Plane-scoped object labels require a declared runtime plane axis."
        )
        return plane_axis

    def value_projection(self) -> RuntimePlaneAxisValueProjection:
        plane_axis = type(self).value_plane_axis(self.labels.plane_axis)
        return RuntimePlaneAxisValueProjection.preserve(
            axis=plane_axis,
            axis_size=len(self.labels.object_label_domain().declared_object_id_domains),
            source_aliases=self.labels.source_aliases,
        )


@dataclass(frozen=True, kw_only=True)
class DeclaredObjectLabelIdentityFields:
    """Shared optional payload-wide declared object count and object IDs."""

    __slots__ = ()

    declared_object_count: int | None = None
    declared_object_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ObjectLabelDomain(DeclaredObjectLabelIdentityFields):
    """Declared object-label identity domain metadata."""

    declared_object_id_domains: tuple[tuple[int, ...], ...] = ()
    scope: type[ObjectLabelDomainScope] = PayloadLabelScope

    def __post_init__(self) -> None:
        if self.declared_object_count is not None:
            count = int(self.declared_object_count)
            if count < 0:
                raise ValueError(
                    "ObjectLabelDomain.declared_object_count cannot be negative."
                )
            object.__setattr__(self, "declared_object_count", count)
        object.__setattr__(
            self,
            "declared_object_ids",
            self._normalize_ids(self.declared_object_ids, "declared_object_ids"),
        )
        object.__setattr__(
            self,
            "declared_object_id_domains",
            tuple(
                (
                    self._normalize_ids(domain, "declared_object_id_domains")
                    for domain in self.declared_object_id_domains
                )
            ),
        )
        ObjectLabelDomainScope.require_member(self.scope).validate_declared_domain(self)

    def require_no_payload_wide_ids(self) -> None:
        if self.declared_object_count is not None or self.declared_object_ids:
            raise ValueError(
                "Plane-scoped object-label domains cannot also declare a payload-wide "
                "object count or object-ID domain."
            )

    @staticmethod
    def _normalize_ids(
        ids: tuple[int, ...] | list[int], field_name: str
    ) -> tuple[int, ...]:
        normalized = tuple((int(object_id) for object_id in ids))
        if any((object_id <= 0 for object_id in normalized)):
            raise ValueError(f"ObjectLabelDomain.{field_name} IDs must be positive.")
        return tuple(sorted(dict.fromkeys(normalized)))

    @classmethod
    def declared(
        cls,
        *,
        scope: type[ObjectLabelDomainScope] = PayloadLabelScope,
        declared_object_count: int | None = None,
        declared_object_ids: DeclaredObjectIds = (),
        declared_object_id_domains: tuple[tuple[int, ...], ...] = (),
    ) -> ObjectLabelDomain:
        """Return a normalized object-label domain declaration."""
        return cls(
            declared_object_count=declared_object_count,
            declared_object_ids=(
                tuple(declared_object_ids) if declared_object_ids is not None else ()
            ),
            declared_object_id_domains=declared_object_id_domains,
            scope=scope,
        )

    def explicit_id_domain(self) -> tuple[int, ...] | None:
        """Return this declaration as IDs, or ``None`` if it is undeclared."""
        if self.declared_object_ids:
            return self.declared_object_ids
        if self.declared_object_count is not None:
            return tuple(range(1, self.declared_object_count + 1))
        return None

    def require_explicit_id_domain(self, *, context: str) -> tuple[int, ...]:
        """Return declared IDs or reject an undeclared semantic domain."""
        object_ids = self.explicit_id_domain()
        if object_ids is None:
            raise ValueError(
                f"{context} requires an explicit object-ID domain; label contents "
                "cannot declare semantic identity."
            )
        return object_ids

    def with_scope(self, scope: type[ObjectLabelDomainScope]) -> ObjectLabelDomain:
        """Return this object-label declaration with the requested domain scope."""
        normalized_scope = ObjectLabelDomainScope.require_member(scope)
        return self.scope.for_ids_per_plane_with_scope(normalized_scope, self)

    def project_slice(self, slice_index: int, slice_count: int) -> ObjectLabelDomain:
        """Return the object-label domain carried by one PURE_2D slice."""
        normalized_index = int(slice_index)
        normalized_count = int(slice_count)
        if normalized_count <= 0:
            raise ValueError("Object-label slice_count must be positive.")
        if normalized_index < 0 or normalized_index >= normalized_count:
            raise ValueError(
                f"Object-label slice_index {normalized_index} is outside slice_count {normalized_count}."
            )
        self.scope.require_plane_scoped(
            "Runtime-slice projection requires a plane-scoped object-label "
            f"domain, got {self.scope.name!r}."
        )
        if not self.declared_object_id_domains:
            raise ValueError(
                "Plane-scoped object-label projection requires one declared "
                "object-ID domain per runtime slice."
            )
        if len(self.declared_object_id_domains) != normalized_count:
            raise ValueError(
                f"Plane-scoped object-label domains must match PURE_2D slice count: {len(self.declared_object_id_domains)} domains for {normalized_count} slices."
            )
        return self.project_planes((normalized_index,))

    def project_planes(self, plane_indices: Iterable[int]) -> ObjectLabelDomain:
        """Return the object-label domain carried by selected plane indexes."""
        normalized_indices = tuple((int(index) for index in plane_indices))
        self.scope.require_plane_scoped(
            "Object-label plane projection requires a plane-scoped domain."
        )
        if not self.declared_object_id_domains:
            raise ValueError(
                "Object-label plane projection requires declared per-plane "
                "object-ID domains."
            )
        if not normalized_indices:
            domains: tuple[tuple[int, ...], ...] = ()
        elif any(
            (
                index < 0 or index >= len(self.declared_object_id_domains)
                for index in normalized_indices
            )
        ):
            raise ValueError(
                f"Object-label plane projection index is outside declared domain count {len(self.declared_object_id_domains)}: {normalized_indices!r}."
            )
        else:
            domains = tuple(
                (self.declared_object_id_domains[index] for index in normalized_indices)
            )
        if len(domains) == 1:
            return ObjectLabelDomain.declared(
                scope=PayloadLabelScope,
                declared_object_count=0 if not domains[0] else None,
                declared_object_ids=domains[0],
            )
        return ObjectLabelDomain.declared(
            scope=PlaneLabelScope, declared_object_id_domains=domains,
            declared_object_count=self.declared_object_count
        )

    def for_domain_plane_domains(self, labels: Any) -> tuple[tuple[int, ...], ...]:
        """Handle domain presence for PlaneLabelScope.plane_domains."""
        if self.declared_object_count is not None or self.declared_object_ids:
            raise ValueError('Plane-scoped object labels require per-plane object-ID domains, not a payload-wide count or ID domain.')
        plane_count = labels.declared_plane_count()
        if plane_count is None:
            raise ValueError('Plane-scoped object labels require a nominal label-plane representation.')
        if len(self.declared_object_id_domains) != plane_count:
            raise ValueError(f'Plane-scoped object-label domains must match the declared label plane count: {len(self.declared_object_id_domains)} domains for {plane_count} planes.')
        return self.declared_object_id_domains


class ObjectLabelDomainMetadata(ABC):
    """Nominal provider for object-label ID domain metadata."""

    @abstractmethod
    def object_label_domain(self) -> ObjectLabelDomain:
        """Return the declared object-label identity domain."""

    def build_dense_label_value(
        self,
        labels: object,
        *,
        declared_domain: ObjectLabelDomain,
        representation: ObjectLabelRepresentation | None,
        source_spatial_domain: object,
        default_builder,
    ) -> object:
        """Build transformed object labels preserving this source's domain category."""
        del labels, declared_domain, representation, source_spatial_domain
        return default_builder()


class ObjectLabelDomainMetadataStrategy(
    BoundNominalTypeKeyedRegistry, registry_family=True
):
    """Registered extractor for nominal object-label domain metadata."""

    value_context = "Object-label domain metadata"

    @abstractmethod
    def object_label_domain(self) -> ObjectLabelDomain:
        """Return the declared object-label identity domain for the bound value."""

    def declared_plane_domains(self) -> tuple[tuple[int, ...], ...]:
        """Return the bound label value's declared object IDs in measurement-plane order."""
        domain = self.object_label_domain()
        return domain.scope(self.value).plane_domains(domain=domain)


class NominalObjectLabelDomainMetadataStrategy(ObjectLabelDomainMetadataStrategy):
    """Use the domain declared by a nominal object-label domain provider."""

    value_type = ObjectLabelDomainMetadata

    def object_label_domain(self) -> ObjectLabelDomain:
        if not isinstance(self.value, ObjectLabelDomainMetadata):
            raise TypeError(
                f"NominalObjectLabelDomainMetadataStrategy requires ObjectLabelDomainMetadata, got {type(self.value).__name__}."
            )
        return self.value.object_label_domain()


def dense_object_label_id_domain(
    labels: Any,
) -> tuple[int, ...]:
    """Return the explicitly declared semantic object-ID domain."""
    payload_domain = ObjectLabelDomainMetadataStrategy.for_value(
        labels
    ).object_label_domain()
    return payload_domain.require_explicit_id_domain(context="Object-label consumers")


def dense_object_label_measurement_row_domain(
    labels: Any, dense_labels: Any
) -> tuple[int, ...]:
    """Return the declared row domain after validating material label IDs."""
    payload_domain = ObjectLabelDomainMetadataStrategy.for_value(
        labels
    ).object_label_domain()
    declared_domain = payload_domain.require_explicit_id_domain(
        context="Object-label measurement rows"
    )
    present_ids = ObjectLabelIdDomainStrategy.for_value(dense_labels).present_ids()
    undeclared_ids = tuple(
        object_id for object_id in present_ids if object_id not in declared_domain
    )
    if undeclared_ids:
        raise ValueError(
            "Object-label pixels contain IDs outside the declared measurement-row "
            f"domain: {undeclared_ids!r}."
        )
    return declared_domain


class ObjectLabelDomainDeclaration(ABC, metaclass=AutoRegisterMeta):
    """Nominal declaration for transformed object-label identity domains."""

    __registry_key__ = "__name__"
    __skip_if_no_key__ = True

    @abstractmethod
    def declared_domain(self, source: Any, labels: Any) -> ObjectLabelDomain:
        """Return the object-label identity domain for transformed labels."""


@dataclass(frozen=True, slots=True)
class ExplicitObjectLabelDomainDeclaration(ObjectLabelDomainDeclaration):
    """Use an explicitly supplied object-label domain."""

    domain: ObjectLabelDomain

    def declared_domain(self, source: Any, labels: Any) -> ObjectLabelDomain:
        del source, labels
        return self.domain


@dataclass(frozen=True, slots=True)
class PreserveSourceObjectLabelDomainDeclaration(ObjectLabelDomainDeclaration):
    """Preserve source object-label declarations across shape-preserving transforms."""

    def declared_domain(self, source: Any, labels: Any) -> ObjectLabelDomain:
        del labels
        return ObjectLabelDomainMetadataStrategy.for_value(source).object_label_domain()


@dataclass(frozen=True, slots=True)
class PresentObjectLabelIdsDomainDeclaration(ObjectLabelDomainDeclaration):
    """Declare payload-scoped object IDs materially present in transformed labels."""

    def declared_domain(self, source: Any, labels: Any) -> ObjectLabelDomain:
        del source
        return PayloadLabelScope(labels).present_domain()


@dataclass(frozen=True, slots=True)
class PresentPlaneObjectLabelIdsDomainDeclaration(ObjectLabelDomainDeclaration):
    """Declare plane-scoped object IDs materially present in transformed labels."""

    plane_projection: RuntimePlaneAxisValueProjection

    def declared_domain(self, source: Any, labels: Any) -> ObjectLabelDomain:
        del source
        return PlaneLabelScope(labels).present_domain(
            plane_projection=self.plane_projection,
        )


@dataclass(frozen=True, slots=True)
class DenseObjectLabelExtentDomainDeclaration(ObjectLabelDomainDeclaration):
    """Declare the dense positive extent represented by transformed labels."""

    def declared_domain(self, source: Any, labels: Any) -> ObjectLabelDomain:
        del source
        return ObjectLabelDomain(
            declared_object_count=ObjectLabelIdDomainStrategy.for_value(
                labels
            ).max_present_id()
        )


@dataclass(frozen=True, slots=True)
class ProjectedObjectLabelDomainScope(ABC):
    """Measurement-axis and plane queries bound to one label scope and projection."""

    scope: ObjectLabelDomainScope
    projection: RuntimePlaneAxisValueProjection

    @abstractmethod
    def measurement_axis_values(self) -> tuple[int, ...]:
        """Return exact measurement-row axis values represented by labels."""

    def required_measurement_axis_values(self) -> tuple[int, ...]:
        """Return row-axis values required by nonempty declared label planes."""

        axis_values = self.measurement_axis_values()
        plane_domains = self.scope.plane_domains(
            domain=self.scope.labels.object_label_domain(),
        )
        if len(axis_values) != len(plane_domains):
            raise ValueError(
                "Object-label measurement axis and declared plane domains have "
                f"different cardinalities: {len(axis_values)} != "
                f"{len(plane_domains)}."
            )
        return tuple(
            axis_value
            for axis_value, object_ids in zip(
                axis_values,
                plane_domains,
                strict=True,
            )
            if object_ids
        )

    @abstractmethod
    def measurement_planes(self) -> tuple[ObjectLabelValue, ...]:
        """Return label values in the same order as measurement axis values."""


@dataclass(frozen=True, slots=True)
class ProjectedPayloadLabelScope(ProjectedObjectLabelDomainScope):
    """Payload-scoped label projection operations."""

    def measurement_axis_values(self) -> tuple[int, ...]:
        return self.projection.measurement_axis_values_for_payload()

    def required_measurement_axis_values(self) -> tuple[int, ...]:
        """Payload-scoped measurements need no per-plane row coordinate."""
        return ()

    def measurement_planes(self) -> tuple[ObjectLabelValue, ...]:
        return (self.scope.labels,)


@dataclass(frozen=True, slots=True)
class ProjectedPlaneLabelScope(ProjectedObjectLabelDomainScope):
    """Plane-scoped label projection operations."""

    def measurement_axis_values(self) -> tuple[int, ...]:
        return self.projection.selected_planes()

    def measurement_planes(self) -> tuple[ObjectLabelValue, ...]:
        scope_cls = type(self.scope)
        if scope_cls._project_plane_fn is None:
            raise RuntimeError("PlaneLabelScope plane operations not registered.")
        return self.projection.measurement_planes_for_labels(
            self.scope.labels,
            scope_cls._project_plane_fn,
        )


