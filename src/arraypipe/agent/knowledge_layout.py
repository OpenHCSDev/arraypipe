"""Where an application keeps the documents its agents read."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from arraypipe.agent.knowledge_manifest_schema import knowledge_source_projections

SpecT = TypeVar("SpecT")


class KnowledgeDocumentSpecLoader(ABC, Generic[SpecT]):
    """Polymorphic loader port translating a layout's storage into document specs."""

    @abstractmethod
    def from_manifest(self, manifest_path: Path) -> tuple[SpecT, ...]:
        """Load document specs declared by a JSON knowledge manifest."""

    @abstractmethod
    def from_directory(
        self,
        repo_root: Path,
        docs_dir: Path,
        *,
        tags: tuple[str, ...] = (),
    ) -> tuple[SpecT, ...]:
        """Derive document specs directly from markdown files under ``docs_dir``."""


class KnowledgeLayoutBase(ABC):
    """Polymorphic knowledge-document layout owned by an application."""

    @abstractmethod
    def resolve_repo_root(self, fallback_root: Path) -> Path:
        """Return the active knowledge root, or ``fallback_root`` when undeclared."""

    def python_source_root(self, knowledge_root: Path) -> Path:
        """Resolve Python source references against the owning checkout or install."""
        return knowledge_root.resolve()

    def verify_installed_smoke_layout(
        self,
        *,
        package_path: Path,
        forbidden_root: Path,
    ) -> tuple[bool, Path]:
        """Return ``(require_non_empty_catalog, knowledge_root)`` for installed smoke runs."""
        del forbidden_root
        return (False, package_path.parent)

    @abstractmethod
    def source_paths(self, manifest_path: Path | None = None) -> tuple[Path, ...]:
        """Return every declared knowledge source path tracked for freshness."""

    @abstractmethod
    def load_document_specs(
        self,
        loader: KnowledgeDocumentSpecLoader[SpecT],
    ) -> tuple[SpecT, ...]:
        """Load the layout's declared knowledge-base document specs."""

    @abstractmethod
    def require_skill_repo_root(self, app_name: str) -> Path:
        """Return the root hosting agent skill bundles, or fail if undeclared."""


@dataclass(frozen=True, slots=True)
class NoKnowledgeLayout(KnowledgeLayoutBase):
    """Default layout for applications that do not bundle knowledge-base docs."""

    def resolve_repo_root(self, fallback_root: Path) -> Path:
        return fallback_root

    def source_paths(self, manifest_path: Path | None = None) -> tuple[Path, ...]:
        del manifest_path
        return ()

    def load_document_specs(
        self,
        loader: KnowledgeDocumentSpecLoader[SpecT],
    ) -> tuple[SpecT, ...]:
        del loader
        return ()

    def require_skill_repo_root(self, app_name: str) -> Path:
        raise ValueError(f"{app_name} does not declare knowledge_layout.")


@dataclass(frozen=True, slots=True)
class DirectoryKnowledgeLayout(KnowledgeLayoutBase):
    """Directory-backed layout deriving knowledge documents directly from ``*.md`` files."""

    repo_root: Path
    docs_dir: Path
    tags: tuple[str, ...] = ()

    def resolve_repo_root(self, fallback_root: Path) -> Path:
        del fallback_root
        return self.repo_root.resolve()

    def source_paths(self, manifest_path: Path | None = None) -> tuple[Path, ...]:
        del manifest_path
        docs_root = (self.repo_root / self.docs_dir).resolve()
        if not docs_root.is_dir():
            return ()
        return tuple(sorted(path.resolve() for path in docs_root.glob("*.md") if path.is_file()))

    def load_document_specs(
        self,
        loader: KnowledgeDocumentSpecLoader[SpecT],
    ) -> tuple[SpecT, ...]:
        return loader.from_directory(
            self.repo_root.resolve(),
            self.docs_dir,
            tags=self.tags,
        )

    def require_skill_repo_root(self, app_name: str) -> Path:
        del app_name
        return self.repo_root.resolve()


@dataclass(frozen=True)
class KnowledgeLayout(KnowledgeLayoutBase):
    """An application's knowledge manifest, in its source checkout or installed package.

    Documents are read from the checkout when it is present and from the
    package's resource projection otherwise.
    """

    source_checkout_root: Path
    packaged_root: Path
    manifest_relative_path: Path

    def repo_root(self) -> Path:
        """The root holding the knowledge projection in use."""
        if (self.source_checkout_root / self.manifest_relative_path).is_file():
            return self.source_checkout_root
        if (self.packaged_root / self.manifest_relative_path).is_file():
            return self.packaged_root
        return self.source_checkout_root

    def resolve_repo_root(self, fallback_root: Path) -> Path:
        del fallback_root
        return self.repo_root()

    def manifest_path(self) -> Path:
        return self.repo_root() / self.manifest_relative_path

    def verify_installed_smoke_layout(
        self,
        *,
        package_path: Path,
        forbidden_root: Path,
    ) -> tuple[bool, Path]:
        del package_path
        resolved_root = self.repo_root().resolve()
        if resolved_root == forbidden_root.resolve():
            raise AssertionError(
                f"Knowledge root resolved to forbidden source checkout: {resolved_root}"
            )
        manifest = self.manifest_path()
        if not manifest.is_file():
            raise AssertionError(f"Packaged knowledge manifest is missing: {manifest}")
        return (True, resolved_root)

    def is_packaged(self, root: Path) -> bool:
        return root.resolve() == self.packaged_root.resolve()

    def python_source_root(self, knowledge_root: Path) -> Path:
        """Resolve Python references against their owning checkout or installation.

        Installed documents live in a resource projection; their Python sources
        remain in the installed package. Explicit checkout roots stay isolated.
        """
        root = knowledge_root.resolve()
        if self.is_packaged(root):
            return self.source_checkout_root.resolve()
        return root

    def document_closures(
        self, root: Path
    ) -> Mapping[str, Callable[[Path], Mapping[Path, Path]]]:
        """Extra sources a document brings, keyed by its declared projection."""
        return {}

    def root_for_manifest(self, manifest_path: Path) -> Path:
        """Recover the root that owns a manifest at the layout's relative path."""
        resolved_manifest_path = manifest_path.resolve()
        relative_parts = self.manifest_relative_path.parts
        if resolved_manifest_path.parts[-len(relative_parts) :] == relative_parts:
            root = resolved_manifest_path
            for _ in relative_parts:
                root = root.parent
            return root
        return self.repo_root()

    def source_paths(self, manifest_path: Path | None = None) -> tuple[Path, ...]:
        """The manifest and every declared knowledge source, without importing services."""
        selected_manifest_path = manifest_path or self.manifest_path()
        repo_root = self.root_for_manifest(selected_manifest_path)
        try:
            projections = knowledge_source_projections(
                selected_manifest_path,
                source_root=repo_root,
                document_closures=self.document_closures(repo_root),
            )
        except FileNotFoundError:
            return (selected_manifest_path,)
        return tuple(dict.fromkeys(path.resolve() for path in projections.values()))

    def load_document_specs(
        self,
        loader: KnowledgeDocumentSpecLoader[SpecT],
    ) -> tuple[SpecT, ...]:
        return loader.from_manifest(self.manifest_path())

    def require_skill_repo_root(self, app_name: str) -> Path:
        del app_name
        return self.repo_root()
