"""Centralized output filename identity for FunctionStep main-flow writes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from arraypipe.axes.axis_declarations import Axis, AxisFamily
from arraypipe.dataset_sources.filename_parser import FilenameParser
from arraypipe.payload.image_file_serialization import ImageFileFormat
from arraypipe.payload.runtime_array_values import RuntimeArrayData
from arraypipe.source.plane_address import PlaneAddress
from arraypipe.source.source_image_identity import (
    SourceComponentMetadata,
    SourceImageIdentity,
)
from arraypipe.source.source_path_identity import source_path_identity
from arraypipe.steps.function_output_identity_formatting import (
    FunctionOutputComponentValue,
    FunctionOutputFilenameCacheKey,
    FunctionOutputIdentityFormattingBase,
    FunctionOutputMetadataIdentityCacheKey,
    FunctionOutputParsedPathIdentityCacheKey,
)


@dataclass(slots=True)
class FunctionOutputIdentityCache:
    """Processing-context-local cache for output identity filename resolution."""

    parsed_path_identities: dict[
        FunctionOutputParsedPathIdentityCacheKey,
        FunctionOutputIdentity | None,
    ] = field(default_factory=dict)
    filenames_by_identity: dict[
        FunctionOutputFilenameCacheKey,
        str,
    ] = field(default_factory=dict)
    metadata_identities: dict[
        FunctionOutputMetadataIdentityCacheKey,
        FunctionOutputIdentity | None,
    ] = field(default_factory=dict)


@dataclass(frozen=True)
class FunctionOutputPathRequest:
    """Inputs needed to project one runtime output slice into a VFS path."""

    parser: FilenameParser
    output_dir: Path
    output_payload: RuntimeArrayData
    input_path: str | None
    variable_components: Sequence[type[Axis]] = field(default_factory=tuple)
    input_aligned_output: bool = False
    identity_cache: FunctionOutputIdentityCache = field(
        default_factory=FunctionOutputIdentityCache
    )

    def for_request_input_aligned_identity(
        self, owner: type[FunctionOutputIdentity]
    ) -> FunctionOutputIdentity:
        """Handle request presence for FunctionOutputIdentity._input_aligned_identity."""
        if self.input_path is None:
            raise ValueError(
                "FunctionStep output payload has no component identity and no input path is available for input-aligned output identity."
            )
        parsed_identity = owner._parsed_path_identity_with_cache(
            self.parser,
            self.input_path,
            source="input-aligned parsed filename",
            identity_cache=self.identity_cache,
        )
        if parsed_identity is None:
            raise ValueError(
                f"FunctionStep output payload has no component identity and the input path cannot be parsed: {self.input_path!r}."
            )
        return parsed_identity

    def for_request_input_aligned_payload_identity(
        self,
        identity: FunctionOutputIdentity,
        owner: type[FunctionOutputIdentity],
    ) -> FunctionOutputIdentity:
        """Handle request presence for FunctionOutputIdentity._input_aligned_payload_identity."""
        if self.input_path is None:
            return identity
        parsed_identity = owner._parsed_path_identity_with_cache(
            self.parser,
            self.input_path,
            source="input-aligned parsed filename",
            identity_cache=self.identity_cache,
        )
        if parsed_identity is None:
            return identity
        split_component_values = owner._source_stack_identity_component_values(
            self.variable_components
        )
        return identity.for_identity_input_aligned_payload_identity(
            self, split_component_values, parsed_identity, owner
        )


@dataclass(frozen=True)
class FunctionOutputIdentity(FunctionOutputIdentityFormattingBase):
    """Semantic component identity used for one output filename."""

    @property
    def filename_address(self) -> PlaneAddress:
        """Project the retained producer coordinates without parsing its path."""
        return PlaneAddress.from_component_values(
            (component, self.filename_values.get(component.name))
            for component in AxisFamily.active().axes
        )

    def filename_component_metadata(self) -> SourceComponentMetadata:
        """Return parser-compatible metadata used to construct the output filename."""
        metadata = dict(self.filename_values)
        if self.extension is not None:
            metadata["extension"] = self.extension
        return metadata

    def path_for_request(self, request: FunctionOutputPathRequest) -> Path:
        """Construct this identity's path in the request's output directory."""
        return Path(request.output_dir) / self.cached_filename(
            request.parser,
            request.identity_cache,
        )

    @classmethod
    def path_from_request(cls, request: FunctionOutputPathRequest) -> Path:
        """Resolve one runtime slice identity and construct its output path."""
        return cls.from_request(request).path_for_request(request)

    def cached_filename(
        self,
        parser: FilenameParser,
        identity_cache: FunctionOutputIdentityCache,
    ) -> str:
        cache_key = self._filename_cache_key(parser)
        cached = identity_cache.filenames_by_identity.get(cache_key)
        if cached is not None:
            return cached
        filename = self.filename(parser)
        identity_cache.filenames_by_identity[cache_key] = filename
        return filename

    @classmethod
    def _extension_from_path(
        cls,
        path: str,
        *,
        parser: FilenameParser,
        identity_cache: FunctionOutputIdentityCache,
    ) -> str | None:
        identity = cls._parsed_path_identity_with_cache(
            parser,
            path,
            source="source extension",
            identity_cache=identity_cache,
        )
        if identity is not None:
            return identity.extension
        return cls._extension_from_raw(Path(path).suffix)

    @classmethod
    def _extension_from_source(
        cls,
        metadata: SourceComponentMetadata | None,
        path: str | None = None,
        *,
        parser: FilenameParser,
        identity_cache: FunctionOutputIdentityCache,
    ) -> str | None:
        """Honor retained extension declarations before external path decoding."""
        extension = cls._extension_from_metadata(metadata)
        if extension is not None:
            return extension
        if path is None:
            return None
        return cls._extension_from_path(
            path, parser=parser, identity_cache=identity_cache
        )

    @classmethod
    def from_request(cls, request: FunctionOutputPathRequest) -> FunctionOutputIdentity:
        metadata = request.output_payload.metadata
        payload_identity = cls._identity_from_metadata_with_cache(
            request.parser,
            metadata,
            fallback_identity_path=request.input_path,
            variable_components=request.variable_components,
            input_aligned_output=request.input_aligned_output,
            identity_cache=request.identity_cache,
        )
        if payload_identity is not None:
            return payload_identity.for_payload_identity_from_request(request, cls)
        return cls._input_aligned_identity(request)

    @classmethod
    def from_metadata(
        cls,
        parser: FilenameParser,
        metadata: ImagePayloadMetadata,
        *,
        fallback_identity_path: str,
        variable_components: Sequence[type[Axis]] = (),
        input_aligned_output: bool = False,
    ) -> FunctionOutputIdentity | None:
        """Return parser-backed identity carried by image payload metadata."""
        return cls._identity_from_metadata_with_cache(
            parser,
            metadata,
            fallback_identity_path=fallback_identity_path,
            variable_components=variable_components,
            input_aligned_output=input_aligned_output,
            identity_cache=FunctionOutputIdentityCache(),
        )

    @staticmethod
    def _source_stack_identity_component_values(
        variable_components: Sequence[type[Axis]],
    ) -> frozenset[str]:
        return frozenset(
            _item
            for component in variable_components
            for _item in component.for_component_source_stack_identity_component_values()
        )

    @classmethod
    def _identity_from_metadata_with_cache(
        cls,
        parser: FilenameParser,
        metadata: ImagePayloadMetadata,
        *,
        fallback_identity_path: str,
        variable_components: Sequence[type[Axis]],
        input_aligned_output: bool,
        identity_cache: FunctionOutputIdentityCache,
    ) -> FunctionOutputIdentity | None:
        """Return parser-backed identity using a caller-owned identity cache."""
        identity_component_values = cls._source_stack_identity_component_values(
            variable_components,
        )
        metadata_cache_key = FunctionOutputMetadataIdentityCacheKey(
            parser_id=id(parser),
            source_provenance_identity=metadata.source_provenance.equality_identity,
            fallback_identity_path=fallback_identity_path,
            identity_components=tuple(sorted(identity_component_values)),
            input_aligned_output=input_aligned_output,
        )
        if metadata_cache_key in identity_cache.metadata_identities:
            return identity_cache.metadata_identities[metadata_cache_key]
        identity = cls._identity_from_metadata_uncached(
            parser,
            metadata,
            fallback_identity_path=fallback_identity_path,
            identity_component_values=identity_component_values,
            input_aligned_output=input_aligned_output,
            identity_cache=identity_cache,
        )
        identity_cache.metadata_identities[metadata_cache_key] = identity
        return identity

    @classmethod
    def _identity_from_metadata_uncached(
        cls,
        parser: FilenameParser,
        metadata: ImagePayloadMetadata,
        *,
        fallback_identity_path: str,
        identity_component_values: frozenset[str],
        input_aligned_output: bool,
        identity_cache: FunctionOutputIdentityCache,
    ) -> FunctionOutputIdentity | None:
        """Resolve parser-backed identity without consulting the metadata cache."""
        represented_source_identities = (
            metadata.source_provenance.represented_source_identities
        )
        source_plane_count = metadata.source_provenance.source_plane_count
        if source_plane_count > 1:
            if identity_component_values:
                return cls._source_stack_identity_from_provenance(
                    parser,
                    metadata,
                    identity_component_values,
                    fallback_identity_path=fallback_identity_path,
                    input_aligned_output=input_aligned_output,
                    identity_cache=identity_cache,
                )
            return None

        source_metadata = metadata.source_component_metadata
        identity = (
            None
            if source_metadata is None
            else cls._identity_from_metadata(
                source_metadata,
                extension=cls._extension_from_source(
                    source_metadata,
                    metadata.source_path,
                    parser=parser,
                    identity_cache=identity_cache,
                ),
                source="payload component metadata",
            )
        )
        if identity is not None:
            if source_plane_count == 0 and len(represented_source_identities) > 1:
                filename_identity = cls.from_filename_metadata(
                    parser,
                    metadata,
                    fallback_identity_path=fallback_identity_path,
                )
                if filename_identity is None:
                    raise ValueError(
                        "Collapsed FunctionStep output provenance has no "
                        "parser-resolved filename identity."
                    )
                semantic_component_values = dict(identity.component_values)
                if not input_aligned_output:
                    for component_name in identity_component_values:
                        semantic_component_values.pop(component_name, None)
                return replace(
                    identity,
                    component_values=semantic_component_values,
                    extension=cls._first_extension(
                        identity.extension,
                        filename_identity.extension,
                    ),
                    filename_component_values=filename_identity.component_values,
                    source=(
                        f"{identity.source} with retained contributor filename "
                        "provenance"
                    ),
                )
            return cls._complete_identity_from_paths(
                parser,
                identity,
                (
                    (
                        metadata.source_path,
                        "payload source path",
                    ),
                    (
                        fallback_identity_path,
                        "fallback parsed filename",
                    ),
                ),
                identity_cache,
            )

        if len(represented_source_identities) == 1:
            source_identity = represented_source_identities[0]
            source_metadata = source_identity.component_metadata
            identity = (
                None
                if source_metadata is None
                else cls._identity_from_metadata(
                    source_metadata,
                    extension=cls._extension_from_source(
                        source_metadata,
                        source_identity.path,
                        parser=parser,
                        identity_cache=identity_cache,
                    ),
                    source="single represented payload source metadata",
                )
            )
            if identity is not None:
                return cls._complete_identity_from_paths(
                    parser,
                    identity,
                    (
                        (
                            source_identity.path,
                            "single represented payload source path",
                        ),
                        (
                            fallback_identity_path,
                            "fallback parsed filename",
                        ),
                    ),
                    identity_cache,
                )
            parsed_source = source_identity.parsed_path_identity(
                parser,
                cls,
                source="single represented payload source path",
                identity_cache=identity_cache,
            )
            if parsed_source is not None:
                return parsed_source

        return metadata.parsed_source_path_identity(
            parser,
            cls,
            source="payload source path",
            identity_cache=identity_cache,
        )

    @classmethod
    def from_filename_metadata(
        cls,
        parser: FilenameParser,
        metadata: ImagePayloadMetadata,
        *,
        fallback_identity_path: str | None = None,
    ) -> FunctionOutputIdentity | None:
        """Return the identity that should name a filename-addressed output."""
        identity_cache = FunctionOutputIdentityCache()
        represented_source_identities = (
            metadata.source_provenance.represented_source_identities
        )
        represented_source_path = (
            represented_source_identities[0].path
            if represented_source_identities
            else None
        )
        source_metadata = metadata.source_component_metadata
        identity = (
            None
            if source_metadata is None
            else cls._identity_from_metadata(
                source_metadata,
                extension=cls._extension_from_source(
                    source_metadata,
                    metadata.source_path,
                    parser=parser,
                    identity_cache=identity_cache,
                ),
                source="payload component metadata",
            )
        )
        if identity is not None:
            return cls._complete_identity_from_paths(
                parser,
                identity,
                (
                    (
                        metadata.source_path,
                        "payload source path",
                    ),
                    (
                        represented_source_path,
                        "first represented payload source path",
                    ),
                    (
                        fallback_identity_path,
                        "fallback parsed filename",
                    ),
                ),
                identity_cache,
            )

        for path, source in (
            (
                metadata.source_path,
                "payload source path",
            ),
            (
                fallback_identity_path,
                "fallback parsed filename",
            ),
        ):
            if path is None:
                continue
            parsed_identity = cls._parsed_path_identity_with_cache(
                parser,
                path,
                source=source,
                identity_cache=identity_cache,
            )
            if parsed_identity is not None:
                return parsed_identity

        if represented_source_identities:
            return cls._source_stack_source_identity(
                parser,
                represented_source_identities[0],
                0,
                identity_cache,
            )
        return None

    @classmethod
    def _complete_identity_from_paths(
        cls,
        parser: FilenameParser,
        identity: FunctionOutputIdentity,
        candidates: tuple[tuple[str | None, str], ...],
        identity_cache: FunctionOutputIdentityCache,
    ) -> FunctionOutputIdentity:
        return identity.for_identity_complete_identity_from_paths(
            candidates, parser, cls, identity_cache
        )

    @classmethod
    def _parsed_path_identity_with_cache(
        cls,
        parser: FilenameParser,
        path: str,
        *,
        source: str,
        identity_cache: FunctionOutputIdentityCache,
    ) -> FunctionOutputIdentity | None:
        cache_key = FunctionOutputParsedPathIdentityCacheKey(
            parser_id=id(parser),
            path_name=source_path_identity(path).name,
            source=source,
        )
        if cache_key in identity_cache.parsed_path_identities:
            return identity_cache.parsed_path_identities[cache_key]
        identity = cls._parsed_path_identity(parser, path, source=source)
        identity_cache.parsed_path_identities[cache_key] = identity
        return identity

    @classmethod
    def _parsed_path_identity(
        cls,
        parser: FilenameParser,
        path: str,
        *,
        source: str,
    ) -> FunctionOutputIdentity | None:
        parsed = parser.parse_filename(source_path_identity(path).name)
        if parsed is None:
            return None
        return FunctionOutputIdentity(
            component_values=cls.component_values_from_parsed(parsed),
            extension=parsed.extension,
            source=source,
        )

    @classmethod
    def _source_stack_identity_from_provenance(
        cls,
        parser: FilenameParser,
        metadata: ImagePayloadMetadata,
        identity_component_values: frozenset[str],
        *,
        fallback_identity_path: str,
        input_aligned_output: bool,
        identity_cache: FunctionOutputIdentityCache,
    ) -> FunctionOutputIdentity:
        source_provenance = metadata.source_provenance
        semantic_source_identities = tuple(
            source_provenance.for_source_plane(plane_index).scalar_source_identity
            for plane_index in range(source_provenance.source_plane_count)
        )
        plane_identities = tuple(
            cls._source_stack_source_identity(
                parser,
                source_identity,
                identity_index,
                identity_cache,
            )
            for identity_index, source_identity in enumerate(semantic_source_identities)
        )
        semantic_component_values = cls._source_stack_semantic_component_values(
            plane_identities,
            identity_component_values,
            allow_non_identity_variation=input_aligned_output,
        )
        extension = cls._source_stack_extension(
            plane_identities,
            identity_component_values,
            fallback_identity_path=fallback_identity_path,
            parser=parser,
            identity_cache=identity_cache,
        )
        represented_source_identities = source_provenance.represented_source_identities
        if not represented_source_identities:
            raise ValueError(
                "FunctionStep output source stack has no represented source identity."
            )
        filename_identity = cls._source_stack_source_identity(
            parser,
            represented_source_identities[0],
            0,
            identity_cache,
        )
        filename_component_values = dict(filename_identity.component_values)
        return FunctionOutputIdentity(
            component_values=semantic_component_values,
            extension=extension,
            source=(
                "multi-plane payload provenance over identity components "
                f"{tuple(sorted(identity_component_values))!r}"
            ),
            filename_component_values=filename_component_values,
        )

    @classmethod
    def _source_stack_source_identity(
        cls,
        parser: FilenameParser,
        source_identity: SourceImageIdentity,
        identity_index: int,
        identity_cache: FunctionOutputIdentityCache,
    ) -> FunctionOutputIdentity:
        source_metadata = source_identity.component_metadata
        identity = (
            None
            if source_metadata is None
            else cls._identity_from_metadata(
                source_metadata,
                extension=cls._extension_from_source(
                    source_metadata,
                    source_identity.path,
                    parser=parser,
                    identity_cache=identity_cache,
                ),
                source=f"represented source identity {identity_index} metadata",
            )
        )
        if identity is not None:
            return cls._complete_identity_from_paths(
                parser,
                identity,
                (
                    (
                        source_identity.path,
                        f"represented source identity {identity_index} path",
                    ),
                ),
                identity_cache,
            )
        return source_identity.for_source_identity_source_stack_source_identity(
            parser, cls, identity_cache, identity_index
        )

    @classmethod
    def _source_stack_semantic_component_values(
        cls,
        plane_identities: tuple[FunctionOutputIdentity, ...],
        identity_component_values: frozenset[str],
        *,
        allow_non_identity_variation: bool = False,
    ) -> dict[str, FunctionOutputComponentValue]:
        semantic_keys = cls._source_stack_semantic_component_keys(
            plane_identities,
            identity_component_values,
        )
        semantic_component_values: dict[str, FunctionOutputComponentValue] = {}
        for key in semantic_keys:
            values = tuple(
                identity.component_values.get(key) for identity in plane_identities
            )
            if any(
                key not in identity.component_values for identity in plane_identities
            ):
                raise ValueError(
                    "FunctionStep output source stack provenance has inconsistent "
                    f"component coverage for non-stack component {key!r}."
                )
            if len(frozenset(values)) != 1:
                if allow_non_identity_variation:
                    continue
                raise ValueError(
                    "FunctionStep output source stack provenance varies outside "
                    "identity components. "
                    f"Component {key!r} has values {values!r}; identity components "
                    f"are {tuple(sorted(identity_component_values))!r}."
                )
            semantic_component_values[key] = values[0]
        return semantic_component_values

    @classmethod
    def _source_stack_semantic_component_keys(
        cls,
        plane_identities: tuple[FunctionOutputIdentity, ...],
        identity_component_values: frozenset[str],
    ) -> tuple[str, ...]:
        keys = (
            frozenset(
                key
                for identity in plane_identities
                for key in identity.component_values
            )
            - identity_component_values
        )
        ordered_keys = tuple(
            component.name
            for component in AxisFamily.active().axes
            if component.name in keys
        )
        extra_keys = tuple(sorted(keys - frozenset(ordered_keys)))
        return (*ordered_keys, *extra_keys)

    @classmethod
    def _source_stack_extension(
        cls,
        plane_identities: tuple[FunctionOutputIdentity, ...],
        identity_component_values: frozenset[str],
        *,
        fallback_identity_path: str,
        parser: FilenameParser,
        identity_cache: FunctionOutputIdentityCache,
    ) -> str | None:
        # The input path names the output's file format only when it is an image
        # file. A step whose input is a non-image artifact (labelled objects read
        # from their memory key) takes the format of the source planes instead.
        if ImageFileFormat.is_image_path(fallback_identity_path):
            fallback_extension = cls._extension_from_path(
                fallback_identity_path, parser=parser, identity_cache=identity_cache
            )
            if fallback_extension is not None:
                return fallback_extension

        extensions = tuple(
            _item
            for identity in plane_identities
            for _item in identity.for_identity_source_stack_extension()
        )
        if not extensions:
            return None
        extension = extensions[0]
        if any(candidate != extension for candidate in extensions):
            raise ValueError(
                "FunctionStep output source stack provenance has multiple "
                f"extensions {extensions!r}; identity components are "
                f"{tuple(sorted(identity_component_values))!r}."
            )
        return extension

    @classmethod
    def _input_aligned_identity(
        cls,
        request: FunctionOutputPathRequest,
    ) -> FunctionOutputIdentity:
        return request.for_request_input_aligned_identity(cls)

    @classmethod
    def _input_aligned_payload_identity(
        cls,
        request: FunctionOutputPathRequest,
        identity: FunctionOutputIdentity,
    ) -> FunctionOutputIdentity:
        """Complete unresolved payload identity from the aligned input filename."""
        return request.for_request_input_aligned_payload_identity(identity, cls)

    @classmethod
    def _identity_from_metadata(
        cls,
        metadata: SourceComponentMetadata,
        *,
        extension: str | None,
        source: str,
    ) -> FunctionOutputIdentity | None:
        component_values = cls._component_values_from_source_metadata(metadata)
        if not component_values:
            return None
        return FunctionOutputIdentity(
            component_values=component_values,
            extension=extension,
            source=source,
        )

    def for_identity_complete_identity_from_paths(
        self,
        candidates: tuple[tuple[str | None, str], ...],
        parser: FilenameParser,
        owner: type[FunctionOutputIdentity],
        identity_cache: FunctionOutputIdentityCache,
    ) -> FunctionOutputIdentity:
        """Handle identity presence for FunctionOutputIdentity._complete_identity_from_paths."""
        if self.extension is not None and all(
            (component.name in self.component_values for component in AxisFamily.active().axes)
        ):
            return self
        for path, source in candidates:
            if path is None:
                continue
            parsed_identity = owner._parsed_path_identity_with_cache(
                parser, path, source=source, identity_cache=identity_cache
            )
            if parsed_identity is None:
                continue
            component_values = dict(parsed_identity.component_values)
            component_values.update(self.component_values)
            return FunctionOutputIdentity(
                component_values=component_values,
                extension=owner._first_extension(
                    self.extension, parsed_identity.extension
                ),
                source=f"{self.source} over {parsed_identity.source}",
            )
        return self

    def for_identity_input_aligned_payload_identity(
        self,
        request: FunctionOutputPathRequest,
        split_component_values,
        parsed_identity,
        owner: type[FunctionOutputIdentity],
    ) -> FunctionOutputIdentity:
        """Handle identity presence for FunctionOutputIdentity._input_aligned_payload_identity."""
        if self.filename_component_values is not None:
            component_values = dict(self.component_values)
            if request.input_aligned_output:
                for component_name in (
                    split_component_values & parsed_identity.component_values.keys()
                ):
                    component_values.setdefault(
                        component_name, parsed_identity.component_values[component_name]
                    )
            else:
                for component_name in split_component_values:
                    component_values.pop(component_name, None)
            filename_component_values = dict(parsed_identity.component_values)
            for component_name, component_value in self.filename_component_values.items():
                if request.input_aligned_output and component_name in split_component_values:
                    continue
                filename_component_values[component_name] = component_value
            filename_component_values.update(component_values)
            return replace(
                self,
                component_values=component_values,
                extension=owner._first_extension(
                    self.extension, parsed_identity.extension
                ),
                filename_component_values=filename_component_values,
            )
        component_values = dict(parsed_identity.component_values)
        component_values.update(self.component_values)
        return replace(
            self,
            component_values=component_values,
            extension=owner._first_extension(self.extension, parsed_identity.extension),
            filename_component_values=dict(component_values),
        )

    def for_identity_source_stack_extension(self):
        """Handle identity presence for FunctionOutputIdentity._source_stack_extension."""
        if self.extension is not None:
            yield self.extension

    def for_payload_identity_from_request(
        self,
        request: FunctionOutputPathRequest,
        owner: type[FunctionOutputIdentity],
    ) -> FunctionOutputIdentity:
        """Handle payload_identity presence for FunctionOutputIdentity.from_request."""
        if self.extension is None:
            raise ValueError(
                "FunctionStep output payload carries component identity but no source path or extension. Refusing to borrow an input extension for a semantic payload identity."
            )
        return owner._input_aligned_payload_identity(request, self)
