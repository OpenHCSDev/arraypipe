"""Module-tree views over one endpoint's callable catalog snapshot."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Self

from arraypipe.agent.dto.functions import FunctionCatalogEntry

FunctionCatalogEntryMap = Mapping[str, FunctionCatalogEntry]


@dataclass(slots=True)
class FunctionModuleTreeNode:
    """One module prefix with its ordered catalog entries and child modules.

    Prefixes share the original split module path instead of repeatedly copying
    path strings. Membership is indexed once while reading the catalog; row
    counts and selections never rescan descendant nodes or the full catalog.
    """

    _module_parts: tuple[str, ...]
    _prefix_length: int
    _entries: dict[str, FunctionCatalogEntry] = field(default_factory=dict, repr=False)
    _children: dict[str, Self] = field(default_factory=dict, repr=False)

    @classmethod
    def coerce_optional(cls, value: object) -> Self | None:
        return value if isinstance(value, cls) else None

    @classmethod
    def forest(cls, entries: FunctionCatalogEntryMap) -> tuple[Self, ...]:
        """Index every entry under each declared module prefix in catalog order."""
        roots: dict[str, Self] = {}
        for function_id, entry in entries.items():
            parts = tuple(filter(None, entry.module.split('.'))) or ('unknown',)
            siblings = roots
            for depth, part in enumerate(parts, start=1):
                node = siblings.get(part)
                if node is None:
                    node = cls(parts, depth)
                    siblings[part] = node
                node._entries[function_id] = entry
                siblings = node._children
        return tuple(roots.values())

    @property
    def name(self) -> str:
        return self._module_parts[self._prefix_length - 1]

    @property
    def full_path(self) -> str:
        return '.'.join(self._module_parts[:self._prefix_length])

    @property
    def children(self) -> Mapping[str, Self]:
        return MappingProxyType(self._children)

    @property
    def entries(self) -> FunctionCatalogEntryMap:
        """The exact subtree entries, retaining the endpoint's catalog order."""
        return MappingProxyType(self._entries)

    @property
    def function_count(self) -> int:
        return len(self._entries)

    def filter_description(self) -> str:
        return f'filtered by module: {self.full_path}'
