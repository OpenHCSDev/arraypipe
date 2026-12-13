"""Pipeline file formats a dataset's pipeline can be loaded from, keyed by suffix.

The kernel reads pycodified pipeline documents (``.py``); a domain registers
additional formats from its extension modules.
"""
from __future__ import annotations


from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar

from arraypipe.application import Application
from arraypipe.dataset_sources.discovery import domain_registry_config
from arraypipe.io.pipeline_document import PipelineDocumentCodec
from metaclass_registry import AutoRegisterMeta



class PipelineImporter(ABC, metaclass=AutoRegisterMeta):
    """Reads one pipeline file format into a PipelineDocument."""

    __registry_config__ = domain_registry_config(
        key_attribute="suffix",
        registry_name="pipeline importer",
    )
    suffix: ClassVar[str | None] = None
    title: ClassVar[str]

    @classmethod
    @abstractmethod
    def read(cls, path: Path) -> PipelineDocument: ...

    @staticmethod
    def for_path(path: Path) -> type[PipelineImporter]:
        try:
            return PipelineImporter.__registry__[path.suffix]
        except KeyError:
            suffixes = ", ".join(sorted(PipelineImporter.__registry__))
            raise ValueError(
                f"Pipeline files are {suffixes}; got {path.name}."
            ) from None

    @classmethod
    def display_title(cls) -> str:
        """Human-readable label shown for this importer in file dialogs."""

        return cls.title

    @staticmethod
    def file_filter() -> str:
        """A file-dialog filter derived from the registered importers."""

        return ";;".join(
            f"{importer.display_title()} (*{suffix})"
            for suffix, importer in PipelineImporter.__registry__.items()
        )


class PipelineDocumentImporter(PipelineImporter):
    """Pycodified pipeline document."""

    suffix = ".py"
    title = "Pipelines"

    @classmethod
    def display_title(cls) -> str:
        return f"{Application.active().display_name} Pipelines"

    @classmethod
    def read(cls, path: Path) -> PipelineDocument:
        return PipelineDocumentCodec.from_source(path.read_text(encoding="utf-8"))
