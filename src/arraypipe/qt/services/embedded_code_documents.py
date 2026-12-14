"""Nominal registration of code documents exposed by embedded main-window widgets."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta
from formbridge.services.window_code_document import WindowCodeDocumentDriver
from pyqt_reactive.services.window_manager import WindowManager
from PySide6.QtWidgets import QWidget


class EmbeddedCodeDocumentRegistrationABC(ABC, metaclass=AutoRegisterMeta):
    """Declaration-owned WindowManager registration for one embedded widget."""

    __registry_key__ = "scope_id"
    __skip_if_no_key__ = True

    scope_id: ClassVar[str | None] = None

    @classmethod
    @abstractmethod
    def window_for_main_window(cls, main_window) -> QWidget:
        """Return the embedded widget owned by the main window."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def code_document_driver_for_window(
        cls,
        window: QWidget,
    ) -> WindowCodeDocumentDriver:
        """Return the code-document driver owned by the embedded widget."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class MainWindowEmbeddedCodeDocuments:
    """Bind one desktop main window to register all embedded code documents."""

    main_window: object

    def register(
        self,
        declaration_type: type[EmbeddedCodeDocumentRegistrationABC],
    ) -> None:
        if declaration_type.scope_id is None:
            raise ValueError(
                f"{declaration_type.__name__} does not declare a scope id."
            )
        window = declaration_type.window_for_main_window(self.main_window)
        WindowManager.register(
            declaration_type.scope_id,
            window,
            code_document_driver=declaration_type.code_document_driver_for_window(
                window
            ),
        )

    def register_all(self) -> None:
        for declaration_type in EmbeddedCodeDocumentRegistrationABC.__registry__.values():
            self.register(declaration_type)
