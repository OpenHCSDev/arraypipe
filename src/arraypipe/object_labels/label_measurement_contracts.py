"""Nominal contracts between label scopes and measurement row owners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

LabelValueT = TypeVar("LabelValueT")
LabelDomainT = TypeVar("LabelDomainT")
LabelAxisKeyT = TypeVar("LabelAxisKeyT")


class LabelDomainAxisKeyProvider(ABC, Generic[LabelValueT, LabelAxisKeyT]):
    """A measurement schema constructs the axis keys its label scope selects."""

    @abstractmethod
    def payload_label_domain_axis_key(self) -> LabelAxisKeyT:
        """Return the key for a payload-wide label domain."""

    @abstractmethod
    def plane_label_domain_axis_key(
        self,
        label_payload: LabelValueT,
        *,
        axis_key: tuple[object, ...],
    ) -> LabelAxisKeyT:
        """Validate and return the key for one declared label plane."""


class LabelLocationPlaneProvider(ABC, Generic[LabelValueT, LabelDomainT]):
    """A location-row owner supplies its nominal labels and per-plane domains."""

    label_payload: LabelValueT

    @abstractmethod
    def plane_label_plane_domains(
        self,
        domain: LabelDomainT,
    ) -> tuple[tuple[object, tuple[int, ...]], ...]:
        """Project the label planes paired with their declared object IDs."""
