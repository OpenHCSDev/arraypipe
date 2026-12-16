from __future__ import annotations

import inspect
from collections.abc import Callable
from concurrent.futures import CancelledError
from pathlib import Path
from typing import cast

from formbridge.contracts import AgentWarning
from zmqruntime import OperationCancellation

import arraypipe.array_callable.custom_functions.manager as custom_function_manager
from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.custom_function_registration_dto import (
    CustomFunctionRegistrationDestination,
    CustomFunctionRegistrationDestinationRequest,
    CustomFunctionRegistrationHandle,
    CustomFunctionRegistrationObservation,
    CustomFunctionRegistrationRequest,
    CustomFunctionRegistrationResult,
)
from arraypipe.agent.dto.functions import (
    DEFAULT_FUNCTION_DETAIL_DOC_CHARS,
    FailedCustomFunctionSource,
    FunctionCatalogEntry,
    FunctionCatalogPage,
    FunctionDetail,
    catalog_page,
)
from arraypipe.agent.path_policy import AgentPathPolicy
from arraypipe.agent.services.function_catalog_contract_summary import (
    bounded_detail_doc,
    import_path,
    import_path_candidates,
    metadata_display_name,
    metadata_module,
    noop_status_callback,
    runtime_contract_summary,
)
from arraypipe.agent.services.function_catalog_service_base import (
    FunctionCatalogServiceABC,
    UnknownFunctionIdError,
)
from arraypipe.agent.services.parameter_documentation_policy import (
    CallableParameterDocumentation,
    SummaryView,
)
from arraypipe.application import Application
from arraypipe.array_callable.callable_contract import CallableContract
from arraypipe.array_callable.custom_function_runtime import CustomFunctionRuntimeRegistry
from arraypipe.array_callable.function_reference import (
    FunctionReference,
    function_reference,
)
from arraypipe.array_callable.registry_service import RegistryService
from arraypipe.array_callable.unified_registry import FunctionMetadata
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar
from arraypipe.agent.dto.function_parameter_dto import FunctionParameterSpec
from arraypipe.agent.dto.functions import (
    FunctionCatalogEntryParametersFields,
)


class CatalogSearchRank(Enum):
    """Which catalog text a search matched; lower ``order`` ranks first."""

    order: int
    matched: bool

    def __new__(cls, order: int, matched: bool = True) -> CatalogSearchRank:
        obj = object.__new__(cls)
        obj._value_ = order
        obj.order = order
        obj.matched = matched
        return obj

    ALL_PASS = (0, True)
    EXACT_NAME = (10, True)
    PREFIX_NAME = (20, True)
    NAME_CONTAINS = (30, True)
    ID_CONTAINS = (40, True)
    IMPORT_CONTAINS = (50, True)
    TAG_CONTAINS = (60, True)
    PARAMETER_CONTAINS = (70, True)
    SUMMARY_CONTAINS = (80, True)
    DOC_CONTAINS = (90, True)
    NO_MATCH = (1000, False)


class SignatureView(ABC):
    """How much of a callable signature a catalog entry shows."""

    @classmethod
    @abstractmethod
    def render(cls, signature: inspect.Signature, display_name: str) -> str:
        """Render ``signature`` under ``display_name``."""


class FullSignature(SignatureView):
    @classmethod
    def render(cls, signature: inspect.Signature, display_name: str) -> str:
        return f"{display_name}{signature}"


class CompactSignature(SignatureView):
    parameter_limit: ClassVar[int] = 4

    @classmethod
    def render(cls, signature: inspect.Signature, display_name: str) -> str:
        visible_parameters = tuple(signature.parameters.values())
        if len(visible_parameters) <= cls.parameter_limit:
            return f"{display_name}{signature}"
        parameter_names = ", ".join(
            parameter.name for parameter in visible_parameters[: cls.parameter_limit]
        )
        return f"{display_name}({parameter_names}, ...)"


_SEARCH_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "can", "could", "do", "does", "for", "have",
        "how", "i", "in", "is", "maybe", "my", "of", "or", "please", "the",
        "to", "use", "using", "want", "what", "with",
    }
)


def _search_token_variants(token: str) -> tuple[str, ...]:
    variants = [token]
    if len(token) > 4 and token.endswith("ies"):
        variants.append(f"{token[:-3]}y")
    if len(token) > 3 and token.endswith("s"):
        variants.append(token[:-1])
    return tuple(dict.fromkeys(variants))


@dataclass(frozen=True, slots=True)
class CatalogFilterText:
    text: str = ""
    tokens: tuple[str, ...] = ()

    @classmethod
    def from_request(cls, value: str | None) -> CatalogFilterText:
        return cls.all_pass() if value is None else cls.from_text(value)

    @classmethod
    def all_pass(cls) -> CatalogFilterText:
        return cls()

    @classmethod
    def from_text(cls, value: str) -> CatalogFilterText:
        text = _normalized_search_text(value)
        tokens = []
        seen = set()
        for token in text.split():
            if token in _SEARCH_STOP_WORDS or token in seen:
                continue
            tokens.append(token)
            seen.add(token)
        return cls(text, tuple(tokens))

    def accepts_library_or_tag(
        self,
        library: str,
        backend_tags: tuple[str, ...],
    ) -> bool:
        """Match the registry library or one declaration-owned backend tag."""

        if not self.text:
            return True
        return self.text in {
            _normalized_search_text(value) for value in (library, *backend_tags)
        }

    def search_match(
        self,
        entry: FunctionCatalogEntry,
        metadata: FunctionMetadata,
        parameters: tuple[FunctionParameterSpec, ...] = (),
    ) -> CatalogTextMatch:
        if not self.text:
            return CatalogTextMatch(CatalogSearchRank.ALL_PASS, 0)
        name_text = _normalized_search_text(entry.name)
        function_id_text = _normalized_search_text(entry.function_id)
        import_path_text = _normalized_search_text(entry.import_path)
        tag_text = _normalized_search_text(" ".join(entry.backend_tags))
        if name_text == self.text:
            return CatalogTextMatch(CatalogSearchRank.EXACT_NAME, 10000)
        if name_text.startswith(self.text):
            return CatalogTextMatch(CatalogSearchRank.PREFIX_NAME, 9000)
        matches = []
        for rank, value in (
            (CatalogSearchRank.NAME_CONTAINS, name_text),
            (CatalogSearchRank.ID_CONTAINS, function_id_text),
            (CatalogSearchRank.IMPORT_CONTAINS, import_path_text),
            (CatalogSearchRank.TAG_CONTAINS, tag_text),
            (
                CatalogSearchRank.PARAMETER_CONTAINS,
                _parameter_search_text(parameters),
            ),
            (CatalogSearchRank.SUMMARY_CONTAINS, entry.summary or ""),
            (
                CatalogSearchRank.DOC_CONTAINS,
                CallableParameterDocumentation.for_callable(metadata.func).detail_doc(
                    metadata.doc or ""
                )
                or "",
            ),
        ):
            score = self._text_score(value)
            if score:
                matches.append(CatalogTextMatch(rank, score))
        if not matches:
            return CatalogTextMatch(CatalogSearchRank.NO_MATCH, 0)
        return min(matches, key=lambda match: (-match.score, match.rank.order))

    def _text_score(self, candidate_text: str) -> int:
        text = _normalized_search_text(candidate_text)
        if self.text in text:
            # An exact phrase in a concise declaration is stronger evidence than
            # the same phrase buried in a long imported docstring. This remains
            # backend-neutral and lets callable owners improve discovery by
            # documenting their purpose precisely.
            density_bonus = round(100 * len(self.tokens) / max(1, len(text.split())))
            return 1000 + len(self.tokens) + density_bonus
        matched_count = sum(
            1 for token in self.tokens if self._token_matches_text(token, text)
        )
        if not matched_count:
            return 0
        score = matched_count * 10
        if matched_count == len(self.tokens):
            score += 250
        return score

    @classmethod
    def _token_matches_text(cls, token: str, text: str) -> bool:
        text_tokens = tuple(text.split())
        for variant in cls._token_variants(token):
            if variant in text_tokens:
                return True
            if len(variant) >= 5 and any(
                variant in text_token for text_token in text_tokens
            ):
                return True
        return False

    @staticmethod
    def _token_variants(token: str) -> tuple[str, ...]:
        return _search_token_variants(token)


@dataclass(frozen=True, slots=True)
class CatalogRankedScore:
    """Shared search-match rank and numeric score for catalog matching and ranking."""

    rank: CatalogSearchRank
    score: int


@dataclass(frozen=True, slots=True)
class CatalogTextMatch(CatalogRankedScore):
    @property
    def matched(self) -> bool:
        return self.rank.matched


class FullSummary(SummaryView):
    @classmethod
    def bounded(cls, text: str) -> str:
        return text


class CompactSummary(SummaryView):
    character_limit: ClassVar[int] = 180

    @classmethod
    def bounded(cls, text: str) -> str:
        if len(text) <= cls.character_limit:
            return text
        return f"{text[: cls.character_limit - 3].rstrip()}..."


@dataclass(frozen=True, slots=True)
class CatalogSearchCandidate(CatalogRankedScore):
    entry: FunctionCatalogEntry

    @property
    def sort_key(self) -> tuple[int, int, str, str]:
        return (
            -self.score,
            self.rank.order,
            self.entry.name.casefold(),
            self.entry.function_id,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CatalogSearchProjection(FunctionCatalogEntryParametersFields):
    """Reusable search projection derived from one registry metadata mapping."""

    metadata: FunctionMetadata
    compact_entry: FunctionCatalogEntry


def _normalized_search_text(value: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", value.strip())
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", text).casefold()
    for separator in ("_", "-", ".", ":"):
        text = text.replace(separator, " ")
    return " ".join(text.split())


def _parameter_search_text(
    parameters: tuple[FunctionParameterSpec, ...],
) -> str:
    """Project declaration-owned parameter vocabulary into catalog search."""

    values: list[str] = []
    for parameter in parameters:
        values.extend(
            value
            for value in (
                parameter.name,
                parameter.annotation,
                parameter.default_repr,
                parameter.description,
                parameter.enum_import_path,
                *parameter.enum_members,
                *parameter.enum_values,
            )
            if value
        )
    return " ".join(values)



class LocalFunctionCatalogService(FunctionCatalogServiceABC):
    """Own the local callable catalog, search projections, and custom-function lifecycle."""

    def __init__(self, path_policy: AgentPathPolicy | None = None) -> None:
        super().__init__(path_policy=path_policy)
        self._projection_metadata: dict[str, FunctionMetadata] | None = None
        self._projections: tuple[CatalogSearchProjection, ...] | None = None

    def _runtime_contract_summary(
        self,
        func: Callable,
        contract: CallableContract,
    ):
        """Project the application-neutral callable runtime contract."""
        return runtime_contract_summary(func, contract)

    def prepare(
        self,
        *,
        status_callback: Callable[[str], None] | None = None,
        cancellation: OperationCancellation | None = None,
    ) -> None:
        """Prepare metadata in the owned registry child, including cached catalogs."""

        RegistryService.prepare_persistent_catalog(
            status_callback=status_callback,
            cancellation=cancellation,
        )
        self.prepare_projections(
            status_callback=status_callback, cancellation=cancellation
        )

    def projections_current(self) -> bool:
        """Derive readiness from the original registry and cached public views."""

        with self._state_lock:
            metadata = self._projection_metadata
            if metadata is None or self._projections is None:
                return False
        if metadata != RegistryService.cached_metadata_snapshot():
            return False
        manager = custom_function_manager.CustomFunctionManager(create_storage=False)
        return (
            manager.source_revision() == CustomFunctionRuntimeRegistry.source_revision()
        )

    def _register_custom_function_with_write_admission(
        self,
        request: CustomFunctionRegistrationRequest,
        assert_writable: Callable[[Path | str], Path],
    ) -> CustomFunctionRegistrationResult:
        request = request.admitted(request.admission_policy or self._path_policy)
        admission_policy = request.admission_policy
        if admission_policy is None:
            raise RuntimeError("Custom registration admission produced no path policy.")
        # Caller admission cannot enlarge this server's own policy.
        request.admitted(self._path_policy)
        server_identity = request.require_server_identity()
        manager = custom_function_manager.CustomFunctionManager(create_storage=False)
        if request.persist:
            storage_dir = request.storage_dir
            if storage_dir is None:
                raise RuntimeError(
                    "Persisted registration produced no storage directory."
                )
            if manager.storage_dir.resolve(strict=False) != Path(storage_dir).resolve(
                strict=False
            ):
                raise ValueError(
                    f"Selected endpoint owns custom storage {manager.storage_dir}, "
                    f"not requested {storage_dir}; no source was evaluated."
                )

        def admit_write(path: Path) -> Path:
            assert_writable(path)
            return admission_policy.assert_writable(path)

        registered_functions = manager.register_from_code(
            request.source_code,
            persist=request.persist,
            expected_function_name=request.function_name,
            write_admission=admit_write,
        )
        function_ids = self.function_ids_for_callables(tuple(registered_functions))
        entries: tuple[FunctionCatalogEntry, ...] = tuple(
            self.get(
                function_id,
                max_doc_chars=0,
                compact_signature=request.compact_signature,
            ).entry
            for function_id in function_ids
        )
        source_file_paths = (
            tuple(
                str(manager.source_path_for_function(registered_function))
                for registered_function in registered_functions
            )
            if request.persist
            else ()
        )
        application = cast(type[Application], Application.active())
        return CustomFunctionRegistrationResult(
            schema_version=SCHEMA_VERSION,
            registered_count=len(entries),
            persisted=request.persist,
            storage_dir=str(manager.storage_dir),
            source_file_paths=source_file_paths,
            functions=entries,
            next_steps=tuple(
                f"Call {application.qualified_name('describe_function')}"
                f"(function_id={function_id!r}), then use "
                f"{application.qualified_name('add_function_step')} or "
                "draft-pipeline-step."
                for function_id in function_ids
            ),
            connection=request.connection,
            server_identity=server_identity,
            observation_handle=CustomFunctionRegistrationHandle.from_request(request),
        )

    def _prepare_observation(self, handle: CustomFunctionRegistrationHandle) -> None:
        handle.require_current_owner()

    def _observation_storage_dir(
        self, handle: CustomFunctionRegistrationHandle
    ) -> Path:
        manager = custom_function_manager.CustomFunctionManager(create_storage=False)
        if handle.require_storage_dir().resolve(
            strict=False
        ) != manager.storage_dir.resolve(strict=False):
            raise ValueError(
                "Registration observation reached a different native source store."
            )
        return manager.storage_dir

    def _observe_admitted_custom_function_registration(
        self,
        handle: CustomFunctionRegistrationHandle,
    ) -> CustomFunctionRegistrationObservation:
        published = CustomFunctionRuntimeRegistry.published_sources_for_content(
            handle.content_sha256,
            function_name=handle.function_name,
        )
        persisted = None
        warnings: tuple[AgentWarning, ...] = ()
        if handle.persist:
            manager = custom_function_manager.CustomFunctionManager(
                create_storage=False
            )
            source = handle.require_named_source()
            try:
                manager.require_source(source)
            except (OSError, RuntimeError) as error:
                warnings = (
                    AgentWarning(
                        "registration_source_not_observed",
                        str(error),
                        "Missing/changed current source is not proof of no original mutation; do not replay.",
                    ),
                )
            else:
                persisted = source
        return CustomFunctionRegistrationObservation(
            schema_version=SCHEMA_VERSION,
            handle=handle,
            published_sources=published,
            persisted_source=persisted,
            warnings=warnings,
        )

    def custom_function_registration_destination(
        self, request: CustomFunctionRegistrationDestinationRequest
    ) -> CustomFunctionRegistrationDestination:
        """Project the native store without construction, source execution or IO."""
        manager_type = custom_function_manager.CustomFunctionManager
        storage_dir = manager_type.default_storage_directory()
        return CustomFunctionRegistrationDestination(
            storage_dir=str(storage_dir),
            source_file_path=(
                request.for_request_custom_function_registration_destination(
                    storage_dir, manager_type
                )
            ),
        )

    def search(
        self,
        *,
        query: str | None = None,
        library: str | None = None,
        limit: int = 50,
        compact_signatures: bool = False,
    ) -> FunctionCatalogPage:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        catalog_entries, entries = self._matching_entries(
            query=query,
            library=library,
            compact_signatures=compact_signatures,
            status_callback=noop_status_callback,
        )
        return catalog_page(
            items=entries[:limit],
            catalog_items=catalog_entries,
            total=len(entries),
            limit=limit,
            query=query,
            library=library,
            failed_custom_sources=self._failed_custom_sources(),
        )

    def catalog(
        self,
        *,
        compact_signatures: bool = False,
        status_callback: Callable[[str], None] | None = None,
        cancellation: OperationCancellation | None = None,
    ) -> FunctionCatalogPage:
        """Return the complete authoritative registered-function catalog."""
        catalog_entries, entries = self._matching_entries(
            query=None,
            library=None,
            compact_signatures=compact_signatures,
            status_callback=(
                noop_status_callback if status_callback is None else status_callback
            ),
            cancellation=cancellation,
        )
        return catalog_page(
            items=entries,
            catalog_items=catalog_entries,
            total=len(entries),
            limit=len(entries),
            query=None,
            library=None,
            failed_custom_sources=self._failed_custom_sources(),
        )

    @staticmethod
    def _failed_custom_sources() -> tuple[FailedCustomFunctionSource, ...]:
        """The persisted custom sources this process could not load, with their errors."""
        manager = custom_function_manager.CustomFunctionManager(create_storage=False)
        return tuple(
            FailedCustomFunctionSource(
                name=failure.name,
                file_path=str(failure.file_path),
                error=failure.message,
                line_number=failure.line_number or None,
            )
            for failure in manager.load_failures()
        )

    def _matching_entries(
        self,
        *,
        query: str | None,
        library: str | None,
        compact_signatures: bool,
        status_callback: Callable[[str], None],
        cancellation: OperationCancellation | None = None,
    ) -> tuple[
        tuple[FunctionCatalogEntry, ...],
        tuple[FunctionCatalogEntry, ...],
    ]:
        """Return ranked entries selected from the authoritative registry."""
        query_filter = CatalogFilterText.from_request(query)
        library_filter = CatalogFilterText.from_request(library)
        metadata_by_id = self._all_metadata(
            status_callback=status_callback,
            cancellation=cancellation,
        )
        projections = self._search_projections(
            metadata_by_id,
            status_callback=status_callback,
            cancellation=cancellation,
        )
        candidates = []
        catalog_entries = []
        for projection in projections:
            entry = projection.compact_entry if compact_signatures else projection.entry
            catalog_entries.append(entry)
            if not library_filter.accepts_library_or_tag(
                entry.library,
                entry.backend_tags,
            ):
                continue
            match = query_filter.search_match(
                entry,
                projection.metadata,
                projection.parameters,
            )
            if not match.matched:
                continue
            candidates.append(CatalogSearchCandidate(match.rank, match.score, entry))
        matching_entries = tuple(
            candidate.entry
            for candidate in sorted(
                candidates, key=lambda candidate: candidate.sort_key
            )
        )
        return tuple(catalog_entries), matching_entries

    def _search_projections(
        self,
        metadata_by_id: dict[str, FunctionMetadata],
        *,
        status_callback: Callable[[str], None],
        cancellation: OperationCancellation | None = None,
    ) -> tuple[CatalogSearchProjection, ...]:
        """Project a registry revision once and reuse it across text queries."""

        with self._state_lock:
            if metadata_by_id is not self._projection_metadata:
                self._projection_metadata = metadata_by_id
                self._projections = None
            cached = self._projections
            if cached is not None:
                return cached
        status_callback("Projecting function metadata for the execution endpoint")
        projections = []
        for function_id, metadata in sorted(metadata_by_id.items()):
            if cancellation is not None and cancellation.requested():
                raise CancelledError
            documentation = CallableParameterDocumentation.for_callable(metadata.func)
            signature = documentation.visible_signature()
            entry = self._entry(
                function_id,
                metadata,
                FullSignature,
                FullSummary,
                documentation=documentation,
                visible_signature=signature,
            )
            projections.append(
                CatalogSearchProjection(
                    metadata=metadata,
                    entry=entry,
                    parameters=documentation.parameter_specs(),
                    compact_entry=entry.with_compact_presentation(
                        signature=CompactSignature.render(signature, entry.name),
                        summary_view=CompactSummary,
                    ),
                )
            )
        if cancellation is not None and cancellation.requested():
            raise CancelledError
        projected = tuple(projections)
        with self._state_lock:
            if metadata_by_id is self._projection_metadata:
                self._projections = projected
        return projected

    def _function_id_for_import_path(self, requested_import_path: str) -> str | None:
        for function_id, metadata in sorted(self._all_metadata().items()):
            if requested_import_path in import_path_candidates(function_id, metadata):
                return function_id
        return None

    def resolve(self, function_id: str) -> Callable:
        return self._metadata(function_id).func

    def reference(self, function_id: str) -> FunctionReference:
        """Return the exact compiler reference owned by one catalog declaration."""

        return function_reference(
            self._metadata(function_id).func
        )

    def require_revision(self, revision: str) -> None:
        """Fail unless ``revision`` names current endpoint callable membership."""

        if revision != self.catalog(compact_signatures=True).revision:
            raise ValueError(
                "The execution server function catalog changed after it was read. "
                "Refresh the catalog before selecting a function."
            )

    def function_ids_for_callables(
        self, functions: tuple[Callable, ...]
    ) -> tuple[str, ...]:
        metadata_by_id = self._all_metadata()
        return tuple(
            self._function_id_for_callable(func, metadata_by_id) for func in functions
        )

    @classmethod
    def _function_id_for_callable(
        cls, func: Callable, metadata_by_id: dict[str, FunctionMetadata]
    ) -> str:
        identity_matches = tuple(
            (
                function_id
                for function_id, metadata in metadata_by_id.items()
                if metadata.func is func
            )
        )
        if len(identity_matches) == 1:
            return identity_matches[0]
        semantic_matches = tuple(
            (
                function_id
                for function_id, metadata in metadata_by_id.items()
                if cls._metadata_matches_callable(metadata, func)
            )
        )
        if len(semantic_matches) == 1:
            return semantic_matches[0]
        if not semantic_matches:
            raise UnknownFunctionIdError(func.__name__)
        raise ValueError(
            f"Registered callable {func.__module__}.{func.__name__} matched multiple function ids: {semantic_matches!r}"
        )

    @staticmethod
    def _metadata_matches_callable(metadata: FunctionMetadata, func: Callable) -> bool:
        if metadata.module != func.__module__:
            return False
        return metadata.name == func.__name__ or metadata.original_name == func.__name__

    def _all_metadata(
        self,
        *,
        status_callback: Callable[[str], None] | None = None,
        cancellation: OperationCancellation | None = None,
    ) -> dict[str, FunctionMetadata]:

        custom_function_manager.CustomFunctionManager().load_all_custom_functions()
        return RegistryService.get_all_functions_with_metadata(
            status_callback=status_callback,
            cancellation=cancellation,
        )

    def _metadata(self, function_id: str) -> FunctionMetadata:
        try:
            return self._all_metadata()[function_id]
        except KeyError as exc:
            raise UnknownFunctionIdError(function_id) from exc

    def get(
        self,
        function_id: str,
        *,
        max_doc_chars: int | None = DEFAULT_FUNCTION_DETAIL_DOC_CHARS,
        compact_signature: bool = True,
    ) -> FunctionDetail:
        metadata = self._metadata(function_id)
        func = metadata.func
        documentation = CallableParameterDocumentation.for_callable(func)
        runtime_contract = self._runtime_contract_summary(func, documentation.contract)
        doc = documentation.detail_doc(metadata.doc or "")
        if doc is None:
            bounded_doc, doc_truncated, effective_max_doc_chars = (
                None,
                False,
                max_doc_chars,
            )
        elif max_doc_chars is None:
            bounded_doc, doc_truncated, effective_max_doc_chars = (doc, False, None)
        else:
            bounded_doc, doc_truncated, effective_max_doc_chars = bounded_detail_doc(
                doc, max_doc_chars=max_doc_chars
            )
        return FunctionDetail(
            schema_version=SCHEMA_VERSION,
            entry=self._entry(
                function_id,
                metadata,
                signature_view=(
                    CompactSignature if compact_signature else FullSignature
                ),
                summary_view=CompactSummary,
                documentation=documentation,
            ),
            parameters=documentation.parameter_specs(),
            doc=bounded_doc,
            runtime_contract=runtime_contract,
            doc_truncated=doc_truncated,
            doc_chars=len(doc or ""),
            max_doc_chars=effective_max_doc_chars,
        )

    def _entry(
        self,
        function_id: str,
        metadata: FunctionMetadata,
        signature_view: type[SignatureView] = FullSignature,
        summary_view: type[SummaryView] = FullSummary,
        documentation: CallableParameterDocumentation | None = None,
        visible_signature: inspect.Signature | None = None,
    ) -> FunctionCatalogEntry:
        name = metadata_display_name(function_id, metadata)
        module = metadata_module(metadata)
        library = metadata.get_registry_name()
        callable_doc = documentation or CallableParameterDocumentation.for_callable(
            metadata.func
        )
        if visible_signature is None:
            visible_signature = callable_doc.visible_signature()
        signature = signature_view.render(visible_signature, name)
        summary = callable_doc.summary(metadata.doc or "", summary_view)
        backend_tags = tuple(str(tag) for tag in (metadata.tags or ()))
        return FunctionCatalogEntry(
            function_id=function_id,
            name=name,
            module=module,
            library=library,
            import_path=import_path(module, name),
            signature=signature,
            summary=summary,
            backend_tags=backend_tags,
        )
