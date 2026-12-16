"""Shared ArrayPipe manager-widget declaration mixins."""

from __future__ import annotations

from typing import ClassVar

from pyqt_reactive.services.window_manager import WindowManager
from pyqt_reactive.widgets.shared.clickable_help_components import (
    HelpButton,
    HelpContext,
)
from pyqt_reactive.widgets.shared.responsive_groupbox_title import (
    ResponsiveGroupBoxTitle,
)
from PySide6.QtCore import Signal

from arraypipe.agent.dto.knowledge import KnowledgeBaseDocumentTarget
from arraypipe.application import Application
from arraypipe.authoring.ui_identities import KnowledgeBaseWindowIdentity
from arraypipe.execution.session_events import (
    AvailabilityChanged,
    ExecutionStateChanged,
    SessionEventObserver,
)
from arraypipe.qt.windows.help_window import HelpWindow
from arraypipe.qt.widgets.shared.services.qt_widget_edit_commit import commit_focused_widget_edits
from arraypipe.session.session import Session
from arraypipe.agent.dto.session import SessionOperationResult
from arraypipe.authoring.session.operations import SessionOperation
from arraypipe.authoring.session.views import SessionView


class SingleRowActionManagerMixin(SessionEventObserver):
    """Manager widgets whose button bar is rendered as one row."""

    SESSION_VIEW: ClassVar[type[SessionView]]
    session: Session

    BUTTON_GRID_COLUMNS = 0
    ACTION_REGISTRY: ClassVar[dict[str, object]] = {}
    ENABLE_STATUS_SCROLLING = True
    HELP_KNOWLEDGE_TARGET: ClassVar[KnowledgeBaseDocumentTarget | None] = None
    HELP_KNOWLEDGE_SECTION_ID: ClassVar[str | None] = None
    status_message = Signal(str)

    def _on_session_record(self, record) -> None:
        self.on_session_event(record.event)

    def on_availability_changed(self, event: AvailabilityChanged) -> None:
        del event
        self.update_button_states()

    def on_execution_state_changed(self, event: ExecutionStateChanged) -> None:
        del event
        self.update_button_states()

    def install_context_help_button(
        self,
        *,
        title_layout: ResponsiveGroupBoxTitle,
        object_name: str,
    ):
        """Place the managed knowledge-browser action beside the manager title."""
        help_button = HelpButton(
            help_context=HelpContext(
                color_scheme=self.color_scheme,
                parent=title_layout,
            ),
            text="Help",
        )
        help_button.clicked.disconnect(help_button.show_help)
        help_button.clicked.connect(self.show_managed_help)
        help_button.setObjectName(object_name)
        help_button.setToolTip(
            f"Open the {Application.active().display_name} knowledge base"
        )
        title_layout.set_help_widget(help_button)
        return help_button

    def show_managed_help(self) -> None:
        """Open the canonical managed knowledge window at this manager's target."""
        knowledge_window_id = KnowledgeBaseWindowIdentity.require_value()
        self.service_adapter.main_window.show_window(
            knowledge_window_id,
            hide_if_startup=False,
        )
        help_window = WindowManager.get_window(knowledge_window_id)
        if not isinstance(help_window, HelpWindow):
            raise TypeError(
                f"Expected managed HelpWindow, got {type(help_window).__name__}"
            )
        target = self.resolved_help_knowledge_target()
        if target is not None:
            help_window.open_target(target)

    @classmethod
    def resolved_help_knowledge_target(cls) -> KnowledgeBaseDocumentTarget | None:
        """Resolve an explicit help target or build one from the active application."""
        if cls.HELP_KNOWLEDGE_TARGET is not None:
            return cls.HELP_KNOWLEDGE_TARGET
        if cls.HELP_KNOWLEDGE_SECTION_ID is None:
            return None
        document_id = Application.active().basic_interface_document_id
        if document_id is None:
            return None
        return KnowledgeBaseDocumentTarget(
            document_id=document_id,
            section_id=cls.HELP_KNOWLEDGE_SECTION_ID,
        )

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if "SESSION_VIEW" in cls.__dict__:
            cls.BUTTON_CONFIGS = [
                (operation.label, operation.operation_id, operation.tooltip)
                for operation in cls.SESSION_VIEW.operations
            ]

    def selection_scope_ids(self) -> tuple[str, ...]:
        """Scope ids the view's operations act on for the current selection."""

        raise NotImplementedError

    def request_for(self, operation: SessionOperation) -> object | None:
        return operation.handle_request_for(self)

    def handle_button_action(self, operation_id: str) -> None:
        commit_focused_widget_edits()
        operation = SessionOperation.named(operation_id)(self.session).resolved()
        request = self.request_for(operation)
        if request is None:
            return
        self.report_result(operation.invoke(request))

    def report_result(self, result: SessionOperationResult) -> None:
        for error in result.errors:
            self.status_message.emit(error.message)

    def update_button_states(self) -> None:
        selection = self.selection_scope_ids()
        for slot in self.SESSION_VIEW.operations:
            operation = slot(self.session).resolved()
            button = self.buttons[slot.operation_id]
            request = operation.request_for_selection(selection)
            button.setEnabled(operation.available(request) is None)
            button.setText(operation.button_label())
            button.setToolTip(operation.tooltip)
