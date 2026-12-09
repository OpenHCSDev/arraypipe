"""Authoritative Python import provenance for ArrayPipe child processes."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self


@dataclass(frozen=True, slots=True)
class RuntimeImportAuthority:
    """Own the exact import root inherited by a domain's child processes.

    Subclasses declare ``package_name`` once; child interpreters launch modules
    from the exact checkout or installation loaded in the parent process rather
    than guessing from a working directory or environment search path.
    """

    import_root: Path

    package_name: ClassVar[str]

    def __post_init__(self) -> None:
        resolved_root = self.import_root.resolve(strict=False)
        package_init = resolved_root / self.package_name / "__init__.py"
        if not package_init.is_file():
            raise RuntimeError(
                f"{self.package_name!r} runtime import root does not contain the "
                f"loaded package: {resolved_root}"
            )
        object.__setattr__(self, "import_root", resolved_root)

    @classmethod
    def current(cls) -> Self:
        """Derive the import root from the loaded target package spec."""

        spec = importlib.util.find_spec(cls.package_name)
        if spec is None or spec.origin is None:
            raise RuntimeError(
                f"Cannot resolve loaded package origin for {cls.package_name!r}."
            )
        package_root = Path(spec.origin).resolve().parent
        return cls(package_root.parent)

    def module_bootstrap_code(self, module_name: str) -> str:
        """Return code that runs one package module from this exact root."""

        if module_name != self.package_name and not module_name.startswith(
            f"{self.package_name}."
        ):
            raise RuntimeError(
                f"Runtime import authority only launches {self.package_name!r} "
                f"modules, got {module_name!r}."
            )
        return (
            "import runpy, sys; "
            f"sys.path.insert(0, {str(self.import_root)!r}); "
            f"runpy.run_module({module_name!r}, run_name='__main__', alter_sys=True)"
        )

    def module_process_arguments(self, module_name: str) -> tuple[str, str]:
        """Project one module launch to interpreter arguments."""

        return "-c", self.module_bootstrap_code(module_name)


class ImportRootEndpoint:
    """A ZMQ client or server whose code root is its domain's import root.

    Subclasses bind ``authority_cls`` to their domain's
    :class:`RuntimeImportAuthority` subclass so both sides of an execution
    endpoint share one declaration of the launched code root.
    """

    authority_cls: ClassVar[type[RuntimeImportAuthority]]

    @classmethod
    def code_root(cls) -> str:
        return str(cls.authority_cls.current().import_root)
