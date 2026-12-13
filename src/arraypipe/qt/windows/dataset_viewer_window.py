"""Domainless tabbed window for browsing a dataset's files and metadata."""

from __future__ import annotations

import logging
from enum import Enum
from typing import ClassVar, Self

from formbridge.services.tab_identity import TabLabelDeclarationMixin
from objectstate import ScopeKey
from pyqt_reactive.forms.object_form_document_renderer import (
    ObjectFormDocumentRenderer,
    ObjectFormRenderContext,
)
from pyqt_reactive.services.scope_color_service import ScopeColorService
from pyqt_reactive.theming import ColorScheme
from pyqt_reactive.widgets.shared import BaseManagedWindow
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from arraypipe.application import ACTIVE_APPLICATION_ZMQ_CONFIG
from arraypipe.authoring.ui_identities import DatasetBrowserWindowIdentity
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.dataset_sources.interfaces import MetadataHandler
from arraypipe.dataset_sources.workspace_metadata_document import (
    build_metadata_view_document,
)
from arraypipe.qt.config import ProgressUIConfig
from arraypipe.qt.widgets.dataset_browser import DatasetBrowserWidget
from arraypipe.qt.widgets.dataset_browser_model import OrchestratorDataset

logger = logging.getLogger(__name__)


class DatasetViewerTab(TabLabelDeclarationMixin, str, Enum):
    """Dataset-viewer tabs with declaration-owned public labels."""

    def __new__(cls, value: str, label: str) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member.label = label
        return member

    BROWSER = ("dataset_browser", "Files")
    METADATA = ("metadata", "Metadata")


class DatasetViewerWindow(BaseManagedWindow):
    """Tabbed window combining a dataset file browser and lazy-loaded metadata viewer.

    Inherits singleton-per-scope behavior from ``BaseManagedWindow`` so only one
    viewer per dataset scope is open at a time.
    """

    scope_segment: ClassVar[str] = "dataset_viewer"
    window_title_prefix: ClassVar[str] = "Dataset Viewer"
    header_label_prefix: ClassVar[str] = "Dataset"
    browser_tab_label: ClassVar[str] = DatasetViewerTab.BROWSER.label
    metadata_tab_label: ClassVar[str] = DatasetViewerTab.METADATA.label
    browser_scope_segment: ClassVar[str] = DatasetBrowserWindowIdentity.require_value()

    def __init__(
        self,
        orchestrator,
        zmq_config: CheckoutZMQConfig = ACTIVE_APPLICATION_ZMQ_CONFIG,
        progress_config: ProgressUIConfig | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.orchestrator = orchestrator
        self.zmq_config = zmq_config
        self.progress_config = (
            ProgressUIConfig() if progress_config is None else progress_config
        )

        self.scope_id = (
            ScopeKey(str(orchestrator.dataset_root)).child(self.scope_segment)
            if orchestrator
            else None
        )
        self._style_scope_id = (
            str(orchestrator.dataset_root) if orchestrator else None
        )

        if self._style_scope_id:
            self.init_scope_border()

        accent_color = ScopeColorService.instance().get_accent_color(
            self._style_scope_id
        )
        self.color_scheme = ColorScheme()
        if accent_color:
            self.color_scheme.text_accent = (
                accent_color.red(),
                accent_color.green(),
                accent_color.blue(),
            )

        self.file_browser: DatasetBrowserWidget | None = None
        self.browser_tab: QWidget | None = None
        self.metadata_viewer_tab: QWidget | None = None
        self._metadata_viewer_loaded = False
        self._metadata_tab_index = -1

        dataset_name = orchestrator.dataset_root.name if orchestrator else "Unknown"
        self.setWindowTitle(f"{self.window_title_prefix} - {dataset_name}")
        self.setMinimumSize(800, 600)
        self.resize(1200, 800)
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.Dialog)

        self._setup_ui()

    def init_scope_border(self) -> None:
        """Use dataset-level border styling to match the dataset's ConfigWindow."""
        original_scope_id = self.scope_id
        self.scope_id = self._style_scope_id
        try:
            super().init_scope_border()
        finally:
            self.scope_id = original_scope_id

    def _populate_header_actions(self, tab_row: QHBoxLayout) -> None:
        """Optional hook to insert domain-specific buttons before Close."""
        del tab_row

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        tab_row = QHBoxLayout()
        tab_row.setContentsMargins(0, 0, 0, 0)
        tab_row.setSpacing(10)

        self.tab_widget = QTabWidget()
        self.tab_bar = self.tab_widget.tabBar()
        self.tab_bar.setExpanding(False)
        self.tab_bar.setUsesScrollButtons(False)
        tab_row.addWidget(self.tab_bar, 0)

        if self.orchestrator:
            dataset_name = self.orchestrator.dataset_root.name
            full_path = str(self.orchestrator.dataset_root)
            title_text = f"{self.header_label_prefix}: {dataset_name} ({full_path})"
        else:
            title_text = f"{self.header_label_prefix}: Unknown"

        title_label = QLabel(title_text)
        title_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        title_label.setStyleSheet(
            f"color: {self.color_scheme.to_hex(self.color_scheme.text_accent)};"
        )
        title_label.setWordWrap(False)
        title_label.setTextFormat(Qt.TextFormat.PlainText)
        title_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        title_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        tab_row.addWidget(title_label, 1)
        tab_row.addStretch()

        self._populate_header_actions(tab_row)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        close_btn.setStyleSheet(self.color_scheme.styles.generate_button_style())
        tab_row.addWidget(close_btn)

        layout.addLayout(tab_row)

        self.tab_bar.setStyleSheet(f"""
            QTabBar::tab {{
                background-color: {self.color_scheme.to_hex(self.color_scheme.input_bg)};
                color: white;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
                border: none;
            }}
            QTabBar::tab:selected {{
                background-color: {self.color_scheme.to_hex(self.color_scheme.text_accent)};
            }}
            QTabBar::tab:hover {{
                background-color: {self.color_scheme.to_hex(self.color_scheme.button_hover_bg)};
            }}
        """)

        self.browser_tab = self._create_browser_tab()
        self.tab_widget.addTab(self.browser_tab, self.browser_tab_label)

        self.metadata_viewer_tab = self._create_metadata_placeholder_tab()
        self._metadata_viewer_loaded = False
        self._metadata_tab_index = self.tab_widget.addTab(
            self.metadata_viewer_tab,
            self.metadata_tab_label,
        )
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        content_container = QWidget()
        content_layout = QVBoxLayout(content_container)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        stacked_widget = self.tab_widget.findChild(QStackedWidget)
        if stacked_widget:
            content_layout.addWidget(stacked_widget)

        layout.addWidget(content_container)

    def _create_browser_tab(self) -> QWidget:
        browser = DatasetBrowserWidget(
            OrchestratorDataset(
                self.orchestrator,
                scope_parent=self.scope_id,
                browser_scope_segment=self.browser_scope_segment,
            ),
            color_scheme=self.color_scheme,
            zmq_config=self.zmq_config,
            progress_config=self.progress_config,
            parent=self,
        )
        self.file_browser = browser
        return browser

    def _create_metadata_placeholder_tab(self) -> QWidget:
        placeholder = QWidget()
        layout = QVBoxLayout(placeholder)
        layout.setContentsMargins(10, 10, 10, 10)
        label = QLabel("Open this tab to load metadata...")
        layout.addWidget(label)
        layout.addStretch()
        return placeholder

    def _on_tab_changed(self, index: int) -> None:
        if self._metadata_viewer_loaded or index != self._metadata_tab_index:
            return

        self._metadata_viewer_loaded = True
        metadata_viewer = self._create_metadata_viewer_tab()
        with QSignalBlocker(self.tab_widget):
            self.tab_widget.removeTab(index)
            self.tab_widget.insertTab(
                index,
                metadata_viewer,
                self.metadata_tab_label,
            )
            self.tab_widget.setCurrentIndex(index)
        self.metadata_viewer_tab = metadata_viewer

    def _create_metadata_viewer_tab(self) -> QWidget:
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(5, 5, 5, 5)

        try:
            metadata_handler: MetadataHandler = (
                self.orchestrator.source_handler.metadata_handler
            )
            dataset_root = self.orchestrator.dataset_root
            document = build_metadata_view_document(
                metadata_handler,
                dataset_root,
                self.orchestrator.source_handler,
            )
            ObjectFormDocumentRenderer(
                ObjectFormRenderContext(
                    parent=container,
                    scope_id=self._style_scope_id,
                    color_scheme=self.color_scheme,
                    exclude_params=("image_files", "workspace_mapping"),
                )
            ).render(layout, document)
        except Exception as error:
            logger.exception("Failed to load metadata")
            error_label = QLabel(f"<b>Error loading metadata:</b><br>{error!s}")
            error_label.setWordWrap(True)
            error_label.setStyleSheet("color: red; padding: 10px;")
            layout.addWidget(error_label)

        layout.addStretch()
        scroll_area.setWidget(container)
        return scroll_area

    def cleanup(self) -> None:
        if self.file_browser is not None:
            self.file_browser.cleanup()

    def closeEvent(self, event) -> None:
        self.cleanup()
        super().closeEvent(event)
