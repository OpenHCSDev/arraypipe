"""Reusable PySide6 ``SourceDocument`` Studio window (tabbed ``DeclaredForm``s + ``QtHostSwitcher`` + Python editor)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from formbridge.forms.declared_fields import FormPage
from pycodify import SourceDocument
from pyqt_reactive.forms.declared_form import DeclaredForm
from pyqt_reactive.theming import ColorScheme
from pyqt_reactive.widgets.shared.remote_host_switcher import (
    QtHostPickerHost,
    QtHostSwitcher,
)
from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from arraypipe.studio.controller import (
    DEFAULT_STUDIO_STREAM_HOST,
    DEFAULT_STUDIO_STREAM_PORT,
    EndpointStateHostController,
    SourceDocumentController,
    SourceDocumentStudioUiMixin,
)



class QtEndpointHostPicker(QObject, QtHostPickerHost, EndpointStateHostController):
    """Cooperative Qt ``HostPickerHost`` retargeting endpoint fields on ``ObjectState``."""

    def __init__(
        self,
        state,
        *,
        service_namespace: str,
        profiles_dir: Path | None = None,
        default_host: str = DEFAULT_STUDIO_STREAM_HOST,
        default_port: int = DEFAULT_STUDIO_STREAM_PORT,
        parent: QObject | None = None,
    ) -> None:
        QObject.__init__(self, parent)
        EndpointStateHostController.__init__(
            self,
            state,
            service_namespace=service_namespace,
            profiles_dir=profiles_dir,
            default_host=default_host,
            default_port=default_port,
        )

    def copy_to_clipboard(self, text: str) -> None:
        QtHostPickerHost.copy_to_clipboard(self, text)
        EndpointStateHostController.copy_to_clipboard(self, text)

    def paste_profile(self, accept_json: Callable[[str], object]) -> None:
        EndpointStateHostController.paste_profile(self, accept_json)
        QtHostPickerHost.paste_profile(self, accept_json)

    def show_host_warning(self, message: str, title: str = "Remote Host") -> None:
        EndpointStateHostController.show_host_warning(self, message, title=title)
        QtHostPickerHost.show_host_warning(self, message, title=title)


class QtSourceDocumentStudioWindow(SourceDocumentStudioUiMixin, QMainWindow):
    """Reusable PySide6 Studio window over any ``SourceDocumentController``."""

    def __init__(
        self,
        controller: SourceDocumentController[SourceDocument],
        *,
        pages: Sequence[FormPage],
        window_title: str,
        service_namespace: str = "arraypipe",
        profiles_dir: Path | None = None,
        host_picker: QtEndpointHostPicker | None = None,
        color_scheme: ColorScheme | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self.host_picker = host_picker or QtEndpointHostPicker(
            self.controller.state,
            service_namespace=service_namespace,
            profiles_dir=profiles_dir,
            parent=self,
        )
        self.host_controller = self.host_picker
        self.color_scheme = color_scheme or ColorScheme()
        self.setWindowTitle(window_title)
        self.resize(1220, 800)

        self.tabs = QTabWidget(self)
        self.page_forms: list[DeclaredForm] = []
        active_pages = tuple(pages) or (FormPage("Parameters"),)
        paged = bool(tuple(pages))
        for page in active_pages:
            page_form = DeclaredForm(
                self.controller.state,
                self.color_scheme,
                self,
                page=page if paged else None,
            )
            scroll = QScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setWidget(page_form)
            self.tabs.addTab(scroll, page.title or "Parameters")
            self.page_forms.append(page_form)

        self.host_switcher = QtHostSwitcher(
            self.host_picker,
            color_scheme=self.color_scheme,
            parent=self,
        )
        self.host_switcher.hide()

        self.toggle_hosts_button = QPushButton("Switch Remote Host...")
        self.toggle_hosts_button.clicked.connect(self.toggle_host_switcher)
        self.reset_button = QPushButton("Reset Defaults")
        self.reset_button.clicked.connect(self.reset_studio_defaults)
        self.apply_script_button = QPushButton("Apply Python Script -> Form")
        self.apply_script_button.clicked.connect(self.apply_editor_script)

        button_row = QHBoxLayout()
        button_row.addWidget(self.toggle_hosts_button)
        button_row.addWidget(self.reset_button)
        button_row.addWidget(self.apply_script_button)

        left_pane = QWidget(self)
        left_layout = QVBoxLayout(left_pane)
        left_layout.addLayout(button_row)
        left_layout.addWidget(self.host_switcher)
        left_layout.addWidget(self.tabs, stretch=1)

        self.status_label = QLabel(self.host_picker.last_status, self)
        self.source_editor = QPlainTextEdit(self)
        right_pane = QWidget(self)
        right_layout = QVBoxLayout(right_pane)
        right_layout.addWidget(self.status_label)
        right_layout.addWidget(self.source_editor, stretch=1)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(left_pane)
        splitter.addWidget(right_pane)
        splitter.setSizes([580, 640])
        self.setCentralWidget(splitter)

        self.controller.on_document_changed(self._on_document_updated)
        self.sync_view_from_state()

    def _on_document_updated(self, _doc: SourceDocument) -> None:
        self.sync_view_from_state()
        self.set_status_banner(self.host_picker.last_status)

    def toggle_host_switcher(self) -> None:
        next_visible = not self.host_switcher.isVisible()
        self.host_switcher.setVisible(next_visible)
        if next_visible:
            self.host_switcher.relist()

    def current_script_editor_text(self) -> str:
        return self.source_editor.toPlainText()

    def set_script_editor_text(self, source: str) -> None:
        if self.source_editor.toPlainText() != source:
            self.source_editor.setPlainText(source)

    def set_status_banner(self, message: str) -> None:
        self.status_label.setText(message)

    def closeEvent(self, event: QCloseEvent) -> None:
        for form in self.page_forms:
            form.leave_state()
        super().closeEvent(event)
