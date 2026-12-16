"""Configuration window backed by arraypipe's ``ConfigDocumentCodec``."""

from __future__ import annotations

from typing import ClassVar

from arraypipe.config.config_document import parse_config_document, render_config_document
from pyqt_reactive.windows.config_window import ConfigDocumentFormat, ConfigWindow

from formbridge.bridge.identities import UiStableWindowIdentityDeclaration


class ArrayPipeConfigDocument(ConfigDocumentFormat):
    """The arraypipe configuration document (``ConfigDocumentCodec``)."""

    def render(self, config: object, *, expected_config_type: type, clean_mode: bool) -> str:
        return render_config_document(
            config,
            expected_config_type=expected_config_type,
            clean_mode=clean_mode,
        )

    def from_source(self, source: str, *, expected_config_type: type) -> object:
        return parse_config_document(
            source,
            expected_config_type=expected_config_type,
        )


class ArrayPipeConfigWindow(ConfigWindow):
    """Config windows over arraypipe configuration documents."""

    document_format: ClassVar[ConfigDocumentFormat] = ArrayPipeConfigDocument()

    def window_manager_scope_id(self) -> str | None:
        if self.scope_id is None:
            return None
        return UiStableWindowIdentityDeclaration.window_id_for_manager_scope(self.scope_id)
