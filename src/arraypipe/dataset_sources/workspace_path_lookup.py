from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class VirtualPathFieldsMixin:
    """Shared virtual and full virtual path declarations."""

    __slots__ = ()

    virtual_path: str
    full_virtual_path: str


@dataclass(frozen=True, slots=True, kw_only=True)
class VirtualWorkspacePathLookup(VirtualPathFieldsMixin):
    """Virtual workspace path identity for source path and metadata lookup."""

    @classmethod
    def from_paths(
        cls,
        virtual_path: str,
        full_virtual_path: str,
    ) -> VirtualWorkspacePathLookup:
        return cls(
            virtual_path=str(virtual_path),
            full_virtual_path=str(full_virtual_path),
        )

    def candidates(self) -> tuple[str, str]:
        return (self.virtual_path, self.full_virtual_path)
