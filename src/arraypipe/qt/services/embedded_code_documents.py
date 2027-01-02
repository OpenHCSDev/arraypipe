"""Nominal registration of code documents exposed by embedded or Tools-menu Studio windows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from formbridge.services.window_code_document import WindowCodeDocumentDriver
from metaclass_registry import AutoRegisterMeta
from pyqt_reactive.services.window_manager import WindowManager
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QWidget


class EmbeddedCodeDocumentRegistrationABC(ABC, metaclass=AutoRegisterMeta):
    """Declaration-owned WindowManager registration for embedded or lazy Studio code-document windows."""

    __registry_key__ = "scope_id"
    __skip_if_no_key__ = True
    __registry__: ClassVar[dict[str, type[EmbeddedCodeDocumentRegistrationABC]]]

    scope_id: ClassVar[str | None] = None
    tools_menu_action_text: ClassVar[str] = ""

    @classmethod
    def _require_scope_id(cls) -> str:
        if cls.scope_id is None:
            raise ValueError(f"{cls.__name__} does not declare a scope id.")
        return cls.scope_id

    @classmethod
    def register_for_main_window(cls, main_window: object) -> None:
        if cls.tools_menu_action_text:
            return
        scope_id = cls._require_scope_id()
        window = cls.window_for_main_window(main_window)
        WindowManager.register(
            scope_id,
            window,
            code_document_driver=cls.code_document_driver_for_window(window),
        )

    @classmethod
    def show_for_main_window(cls, main_window: object) -> QWidget:
        scope_id = cls._require_scope_id()
        created_holder: list[QWidget] = []

        def _factory() -> QWidget:
            win = cls.window_for_main_window(main_window)
            created_holder.append(win)
            return win

        window = WindowManager.show_or_focus(scope_id, _factory)
        if created_holder:
            WindowManager.register(
                scope_id,
                window,
                code_document_driver=cls.code_document_driver_for_window(window),
            )
        return window

    @classmethod
    def _append_tools_menu_action(
        cls,
        main_window: QWidget,
        actions: list[QAction],
    ) -> None:
        if not cls.tools_menu_action_text:
            return
        action = QAction(cls.tools_menu_action_text, main_window)
        action.triggered.connect(
            lambda _checked=False, target_cls=cls: target_cls.show_for_main_window(main_window)
        )
        actions.append(action)

    @classmethod
    def populate_tools_menu_for_all(cls, main_window: QWidget, tools_menu: QMenu) -> None:
        actions: list[QAction] = []
        for reg_cls in EmbeddedCodeDocumentRegistrationABC.__registry__.values():
            reg_cls._append_tools_menu_action(main_window, actions)
        if not actions:
            return
        tools_menu.addSeparator()
        for action in actions:
            tools_menu.addAction(action)

    @classmethod
    @abstractmethod
    def window_for_main_window(cls, main_window) -> QWidget:
        """Return the widget or Studio window owned by the main window."""
        raise NotImplementedError

    @classmethod
    def code_document_driver_for_window(
        cls,
        window,
    ) -> WindowCodeDocumentDriver:
        """Return the code-document driver owned by the widget or Studio window."""
        return window.code_document_driver()
