"""Core filename formatting, qualifier, and cache-key carriers for FunctionOutputIdentity."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Self, TypeAlias

from arraypipe.components.parser_metaprogramming import (
    FilenameParseResult,
    MissingFilenameComponentError,
)
from arraypipe.dataset_sources.filename_parser import FilenameParser
from arraypipe.source.source_image_identity import (
    SourceComponentMetadata,
    SourceImageIdentity,
    SourceImageProvenanceIdentity,
)
from arraypipe.dataset_sources.source_matching import source_component_metadata_items
from arraypipe.dataset_sources.source_metadata import SourceMetadataFields


ParsedFilenameValue: TypeAlias = str | int | float | bool | None
FunctionOutputComponentValue: TypeAlias = str | int
FunctionOutputComponentValues: TypeAlias = Mapping[str, FunctionOutputComponentValue]


class IncompleteFunctionOutputFilenameIdentityError(ValueError):
    """A parser-backed output identity lacks one required source component."""

    def __init__(self, component_name: str, message: str):
        self.component_name = component_name
        super().__init__(message)


@dataclass(frozen=True)
class FunctionOutputParsedPathIdentityCacheKey:
    """Context-local cache identity for parser-derived output identity."""

    parser_id: int
    path_name: str
    source: str


@dataclass(frozen=True)
class FunctionOutputFilenameCacheKey:
    """Context-local cache identity for constructed output filenames."""

    parser_id: int
    component_values: tuple[tuple[str, FunctionOutputComponentValue], ...]
    extension: str | None
    filename_qualifier: str | None


@dataclass(frozen=True)
class FunctionOutputMetadataIdentityCacheKey:
    """Context-local cache identity for payload-metadata-derived output identity."""

    parser_id: int
    source_provenance_identity: SourceImageProvenanceIdentity
    fallback_identity_path: str
    identity_components: tuple[str, ...]
    input_aligned_output: bool


@dataclass(frozen=True)
class FunctionOutputIdentityFormattingBase:
    """Component fields, qualifier formatting, and parser-backed filename construction."""

    component_values: FunctionOutputComponentValues
    extension: str | None
    source: str
    filename_component_values: FunctionOutputComponentValues | None = field(
        default=None,
        kw_only=True,
    )
    filename_qualifier: str | None = field(default=None, kw_only=True)

    @staticmethod
    def validate_output_paths(
        output_paths: Sequence[str],
        *,
        input_paths: Sequence[str],
        step_name: str,
        pattern_repr: str,
        identities: Sequence[FunctionOutputIdentityFormattingBase] = (),
    ) -> None:
        """Reject filename collisions before publishing a resolved output batch."""
        counts: dict[str, int] = {}
        for path in output_paths:
            counts[path] = counts.get(path, 0) + 1
        duplicates = tuple(path for path, count in counts.items() if count > 1)
        if not duplicates:
            return
        details = tuple(
            f"#{index}: input={input_paths[index] if index < len(input_paths) else None!r}, "
            f"output={output_paths[index]!r}, "
            f"identity={dict(identity.component_values)!r}, "
            f"filename_identity={dict(identity.filename_values)!r}, "
            f"source={identity.source!r}"
            for index, identity in enumerate(identities)
        )
        raise ValueError(
            f"Step {step_name!r} produced duplicate output path(s) "
            f"for pattern {pattern_repr}: {duplicates!r}. Input files: "
            f"{tuple(input_paths)!r}. Output identity details: {details!r}."
        )

    @property
    def filename_values(self) -> FunctionOutputComponentValues:
        """Storage coordinates, distinct from collapsed semantic components."""
        return (
            self.filename_component_values
            if self.filename_component_values is not None
            else self.component_values
        )

    def component_metadata(
        self,
        source_metadata: SourceComponentMetadata | None = None,
    ) -> SourceComponentMetadata:
        """Project semantic coordinates without rewriting acquisition file facts.

        The output's storage extension belongs to filename_component_metadata;
        it is not a new fact about the source carried by an image payload.
        """
        metadata = source_metadata if source_metadata is not None else {}
        return SourceMetadataFields.with_fields(
            SourceMetadataFields.composition_snapshot(metadata),
            self.component_values,
            components=source_component_metadata_items(self.component_values),
        )

    def with_filename_qualifier(self, qualifier: str) -> Self:
        """Return this identity qualified by a declared output surface name."""
        return replace(
            self,
            filename_qualifier=self._normalize_filename_qualifier(qualifier),
        )

    def without_filename_qualifier(self) -> Self:
        """Return this identity without its output-surface filename qualifier."""
        return replace(self, filename_qualifier=None)

    _unsafe_qualifier_pattern: ClassVar[re.Pattern[str]] = re.compile(
        r"[^A-Za-z0-9_.-]+"
    )

    @classmethod
    def _normalize_filename_qualifier(cls, value: str) -> str:
        qualifier = cls._unsafe_qualifier_pattern.sub("_", str(value).strip())
        qualifier = qualifier.strip("_.-")
        if not qualifier:
            raise ValueError("Filename qualifier cannot be empty.")
        return qualifier

    def filename(self, parser: FilenameParser) -> str:
        """Construct this value's storage filename through the external parser."""
        component_values = dict(self.filename_values)
        extension = self.extension
        try:
            bound = FilenameParseResult.from_wire_mapping(component_values, extension=extension or parser.DEFAULT_EXTENSION)
            filename = parser.construct_filename(bound)
            if self.filename_qualifier is None:
                return filename
            return self._qualified_filename(
                filename,
                self.filename_qualifier,
                extension=bound.extension,
            )
        except MissingFilenameComponentError as exc:
            raise IncompleteFunctionOutputFilenameIdentityError(
                exc.component_name,
                self._construction_error_message(component_values, extension),
            ) from exc
        except Exception as exc:
            raise ValueError(
                self._construction_error_message(component_values, extension),
            ) from exc

    def _construction_error_message(
        self,
        component_values: FunctionOutputComponentValues,
        extension: str | None,
    ) -> str:
        return (
            "Cannot construct FunctionStep output filename from "
            f"{self.source} identity. Components={component_values!r}, "
            f"extension={extension!r}."
        )

    @staticmethod
    def _qualified_filename(
        filename: str,
        qualifier: str,
        *,
        extension: str,
    ) -> str:
        if not filename.endswith(extension):
            raise ValueError(
                "Constructed filename does not retain its declared extension."
            )
        return f"{filename[:-len(extension)]}_{qualifier}{extension}"

    def _filename_cache_key(
        self, parser: FilenameParser
    ) -> FunctionOutputFilenameCacheKey:
        return FunctionOutputFilenameCacheKey(
            parser_id=id(parser),
            component_values=tuple(
                sorted((str(key), value) for key, value in self.filename_values.items())
            ),
            extension=self.extension,
            filename_qualifier=self.filename_qualifier,
        )

    @classmethod
    def _first_extension(cls, *extensions: str | None) -> str | None:
        for extension in extensions:
            if extension is not None:
                return extension
        return None

    @staticmethod
    def _extension_from_raw(raw_extension: ParsedFilenameValue) -> str | None:
        if raw_extension is None:
            return None
        extension = str(raw_extension)
        if not extension:
            return None
        return extension

    @classmethod
    def component_values_from_parsed(
        cls,
        parsed: FilenameParseResult,
    ) -> dict[str, FunctionOutputComponentValue]:
        return {
            str(component.name): SourceMetadataFields.canonical_component_value(
                component, value
            )
            for component, value in parsed.declared_values()
            if value is not None
        }


@dataclass(frozen=True, slots=True)
class FunctionOutputSourceMetadata:
    """Source component metadata bound to output-identity resolution."""

    metadata: SourceComponentMetadata

    def extension(self) -> str | None:
        return FunctionOutputIdentityFormattingBase._extension_from_raw(
            SourceImageIdentity(component_metadata=self.metadata).filename_extension
        )

    def component_values(self) -> dict[str, FunctionOutputComponentValue]:
        return {
            component.name: SourceMetadataFields.canonical_component_value(
                component, value
            )
            for component, value in source_component_metadata_items(self.metadata)
        }

    def extension_from_source(
        self,
        owner: Any,
        path: str | None,
        *,
        parser: FilenameParser,
        identity_cache: Any,
    ) -> str | None:
        """Honor retained extension declarations before external path decoding."""
        extension = self.extension()
        if extension is not None:
            return extension
        if path is None:
            return None
        return owner._extension_from_path(
            path, parser=parser, identity_cache=identity_cache
        )

    def to_identity(
        self,
        owner: Any,
        path: str | None,
        *,
        parser: FilenameParser,
        identity_cache: Any,
        source: str,
    ) -> Any:
        component_values = self.component_values()
        if not component_values:
            return None
        return owner(
            component_values=component_values,
            extension=self.extension_from_source(
                owner,
                path,
                parser=parser,
                identity_cache=identity_cache,
            ),
            source=source,
        )
