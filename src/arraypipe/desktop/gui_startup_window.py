from __future__ import annotations

import json
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from threading import Thread
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta


@dataclass(frozen=True)
class GuiStartupAppSpec:
    """Application identity and launch entry points for early GUI startup."""

    display_name: str
    subtitle: str
    launch_module_name: str
    child_module_name: str
    progress_env_var: str
    handoff_event_env_var: str
    gui_extra_name: str = "gui"

    @property
    def thread_prefix(self) -> str:
        return self.display_name.lower().replace(" ", "-")

    def add_brand_mark(self, brand_row: object) -> None:
        """Optionally attach a brand mark widget to the startup header row."""

    def apply_window_icon(self, app: object, window: object) -> None:
        """Optionally apply an application icon to the Qt app and dialog."""


class _StartupEventPresentationABC(ABC):
    """Nominal presentation boundary for parent-to-window startup events."""

    @abstractmethod
    def present_output(self, message: str) -> None:
        """Present one line emitted during startup."""

    @abstractmethod
    def present_failure(self, message: str, detail: str) -> None:
        """Present a terminal startup failure."""

    @abstractmethod
    def present_ready(self) -> None:
        """Close the window after the main application is ready."""

    @abstractmethod
    def present_parent_stream_closed(self) -> None:
        """Close a non-failure window after its parent stream ends."""


class _StartupEvent(ABC, metaclass=AutoRegisterMeta):
    """A parent-to-window startup event; each kind presents itself.

    ``wire_kind`` is the kind's spelling in the JSON-lines stream.
    """

    __registry_key__ = "wire_kind"
    __skip_if_no_key__ = True

    wire_kind: ClassVar[str | None] = None

    @staticmethod
    @abstractmethod
    def present(
        presenter: _StartupEventPresentationABC, event: dict[str, object]
    ) -> None:
        """Present one decoded event of this kind."""


class _OutputStartupEvent(_StartupEvent):
    wire_kind = "output"

    @staticmethod
    def present(presenter, event) -> None:
        presenter.present_output(str(event.get("message", "")))


class _FailureStartupEvent(_StartupEvent):
    wire_kind = "failure"

    @staticmethod
    def present(presenter, event) -> None:
        presenter.present_failure(
            str(event.get("message", "")), str(event.get("detail", ""))
        )


class _ReadyStartupEvent(_StartupEvent):
    wire_kind = "ready"

    @staticmethod
    def present(presenter, _event) -> None:
        presenter.present_ready()


_PAINTED_EVENT_KIND = "painted"
"""Wire ``kind`` of the child's one startup-window signal: its first paint."""


def _present_startup_event(
    presenter: _StartupEventPresentationABC,
    event: dict[str, object],
) -> bool:
    """Present one recognized wire event through its declaration owner."""

    kind = _StartupEvent.__registry__.get(event.get("kind"))
    if kind is None:
        return False
    kind.present(presenter, event)
    return True


def _run_startup_window_child(spec: GuiStartupAppSpec) -> int:
    """Run the isolated Qt progress surface until the parent reports readiness."""
    from pyqt_reactive.theming import ColorScheme, ThemeManager
    from PySide6.QtCore import QObject, Qt, Signal
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import (
        QApplication,
        QDialog,
        QHBoxLayout,
        QLabel,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QVBoxLayout,
    )

    class _EventBridge(QObject):
        event_received = Signal(dict)
        parent_stream_closed = Signal()

    class _StartupWindow(QDialog):
        def __init__(self, color_scheme) -> None:
            super().__init__()
            self._first_paint_reported = False
            self._color_scheme = color_scheme
            self.setWindowTitle(f"Starting {spec.display_name}")
            self.setMinimumWidth(640)
            self.resize(680, 360)
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)

            layout = QVBoxLayout(self)
            layout.setContentsMargins(24, 22, 24, 20)
            layout.setSpacing(12)

            brand_row = QHBoxLayout()
            brand_row.setContentsMargins(0, 0, 0, 0)
            brand_row.setSpacing(14)

            spec.add_brand_mark(brand_row)

            brand_text = QVBoxLayout()
            brand_text.setContentsMargins(0, 0, 0, 0)
            brand_text.setSpacing(2)

            title = QLabel(spec.display_name)
            title_font = QFont()
            title_font.setPointSize(24)
            title_font.setBold(True)
            title.setFont(title_font)
            title.setObjectName("startupTitle")
            brand_text.addWidget(title)

            subtitle = QLabel(spec.subtitle)
            subtitle.setObjectName("startupSubtitle")
            brand_text.addWidget(subtitle)
            brand_text.addStretch(1)
            brand_row.addLayout(brand_text, 1)
            layout.addLayout(brand_row)

            self.phase_label = QLabel("Starting desktop application…")
            self.phase_label.setWordWrap(True)
            self.phase_label.setObjectName("startupPhase")
            layout.addWidget(self.phase_label)

            self.progress = QProgressBar()
            self.progress.setRange(0, 0)
            self.progress.setTextVisible(False)
            self.progress.setFixedHeight(8)
            layout.addWidget(self.progress)

            self.details = QPlainTextEdit()
            self.details.setReadOnly(True)
            self.details.setPlaceholderText("Startup details will appear here.")
            self.details.document().setMaximumBlockCount(300)
            self.details.setObjectName("startupDetails")
            layout.addWidget(self.details, 1)

            actions = QHBoxLayout()
            actions.addStretch(1)
            self.close_button = QPushButton("Close")
            self.close_button.clicked.connect(self.close)
            self.close_button.hide()
            actions.addWidget(self.close_button)
            layout.addLayout(actions)

            to_hex = color_scheme.to_hex
            self.setStyleSheet(
                color_scheme.styles.generate_dialog_style()
                + color_scheme.styles.generate_button_style()
                + color_scheme.styles.generate_progress_bar_style()
                + f"""
                    QLabel#startupTitle {{
                        color: {to_hex(color_scheme.text_accent)};
                    }}
                    QLabel#startupSubtitle {{
                        color: {to_hex(color_scheme.text_secondary)};
                        font-size: 12px;
                    }}
                    QLabel#startupPhase {{
                        color: {to_hex(color_scheme.text_primary)};
                        font-size: 13px;
                        font-weight: 600;
                    }}
                    QPlainTextEdit#startupDetails {{
                        background: {to_hex(color_scheme.panel_bg)};
                        border: 1px solid {to_hex(color_scheme.border_color)};
                        border-radius: 3px;
                        color: {to_hex(color_scheme.text_secondary)};
                        font-family: monospace;
                        font-size: 10px;
                        padding: 6px;
                    }}
                """
            )

        def paintEvent(self, event) -> None:
            super().paintEvent(event)
            if self._first_paint_reported:
                return
            self._first_paint_reported = True
            if sys.stdout is None:
                return
            try:
                sys.stdout.write(
                    json.dumps({"kind": _PAINTED_EVENT_KIND}) + "\n"
                )
                sys.stdout.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass

        def _append_detail(self, message: str) -> None:
            if not message:
                return
            self.details.appendPlainText(message)
            scrollbar = self.details.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    class _StartupWindowState:
        """Nominal lifecycle state of the startup progress window."""

        @staticmethod
        def parent_stream_closed(presentation: _StartupWindowPresentation) -> None:
            return None

    class _StartingStartupWindowState(_StartupWindowState):
        @staticmethod
        def parent_stream_closed(presentation: _StartupWindowPresentation) -> None:
            presentation._window.close()

    class _ReadyStartupWindowState(_StartupWindowState):
        pass

    class _FailedStartupWindowState(_StartupWindowState):
        pass

    class _StartupWindowPresentation(_StartupEventPresentationABC):
        def __init__(self, window: _StartupWindow) -> None:
            self._window = window
            self._state: type[_StartupWindowState] = _StartingStartupWindowState

        def present_output(self, message: str) -> None:
            status = message if len(message) <= 180 else f"{message[:179]}…"
            self._window.phase_label.setText(status)
            self._window._append_detail(message)

        def present_failure(self, message: str, detail: str) -> None:
            self._state = _FailedStartupWindowState
            self._window.setWindowTitle(f"{spec.display_name} startup failed")
            self._window.phase_label.setText(
                message or f"{spec.display_name} could not start."
            )
            color_scheme = self._window._color_scheme
            self._window.phase_label.setStyleSheet(
                "color: "
                f"{color_scheme.to_hex(color_scheme.status_error)};"
                " font-size: 13px; font-weight: 600;"
            )
            self._window.progress.setRange(0, 1)
            self._window.progress.setValue(0)
            self._window._append_detail(message)
            self._window._append_detail(detail)
            self._window.close_button.show()
            self._window.raise_()
            self._window.activateWindow()

        def present_ready(self) -> None:
            self._state = _ReadyStartupWindowState
            self._window.close()

        def present_parent_stream_closed(self) -> None:
            self._state.parent_stream_closed(self)

    app = QApplication([sys.argv[0]])
    app.setApplicationName(f"{spec.display_name} Startup")
    color_scheme = ColorScheme()
    theme_manager = ThemeManager(color_scheme)
    theme_manager.apply_color_scheme(color_scheme)
    window = _StartupWindow(color_scheme)
    spec.apply_window_icon(app, window)
    presentation = _StartupWindowPresentation(window)
    bridge = _EventBridge()
    bridge.event_received.connect(
        lambda event: _present_startup_event(presentation, event)
    )
    bridge.parent_stream_closed.connect(presentation.present_parent_stream_closed)

    def _read_parent_events() -> None:
        for line in sys.stdin:
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(event, dict):
                bridge.event_received.emit(event)
        bridge.parent_stream_closed.emit()

    Thread(
        target=_read_parent_events,
        name=f"{spec.thread_prefix}-startup-window-events",
        daemon=True,
    ).start()

    screen = app.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        window.move(available.center() - window.rect().center())
    window.show()
    window.raise_()
    window.activateWindow()
    return app.exec()
