"""Domain sections of the global pipeline config.

A domain declares a config section as a dataclass inheriting
:class:`GlobalConfigSection`, in a module its axis family lists in
``config_modules``. The kernel config module imports those modules and adds
every declared section as a ``GlobalPipelineConfig`` field before its fields
are injected. Section modules import nothing from the kernel config, so they
may be imported in any order.
"""
from __future__ import annotations


from collections import deque
from collections.abc import Mapping
from typing import ClassVar


class ConfigSection:
    """A dataclass that becomes a field of the global pipeline config."""

    global_config_options: ClassVar[Mapping[str, object]] = {}

    @classmethod
    def declared_sections(cls) -> tuple[type[ConfigSection], ...]:
        found: list[type[ConfigSection]] = []
        seen: set[type[ConfigSection]] = set()
        pending = deque(cls.__subclasses__())
        while pending:
            section = pending.popleft()
            if section not in seen:
                seen.add(section)
                found.append(section)
                pending.extend(section.__subclasses__())
        return tuple(found)


class GlobalConfigSection(ConfigSection):
    """A domain section registered before kernel sections."""


class SourceConfigSection(ConfigSection):
    """Dataset-source sections registered after core defaults."""


class CallableConfigSection(ConfigSection):
    """Callable defaults registered after dataset-source sections."""
