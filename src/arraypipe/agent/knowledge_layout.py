"""Where an application keeps the documents its agents read."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from arraypipe.agent.knowledge_manifest_schema import knowledge_source_projections


@dataclass(frozen=True)
class KnowledgeLayout:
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

    def manifest_path(self) -> Path:
        return self.repo_root() / self.manifest_relative_path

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
