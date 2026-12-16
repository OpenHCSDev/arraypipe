"""Execution endpoints whose launched code root is the active application's."""

from __future__ import annotations

from arraypipe.application import FromActiveApplication
from typing import ClassVar


class ApplicationImportRootEndpoint:
    """A ZMQ client or server sharing the active application's import authority."""

    authority_cls: ClassVar[type[RuntimeImportAuthority]]

    authority_cls = FromActiveApplication(lambda application: application.import_authority())

    @classmethod
    def code_root(cls) -> str:
        return str(cls.authority_cls.current().import_root)
