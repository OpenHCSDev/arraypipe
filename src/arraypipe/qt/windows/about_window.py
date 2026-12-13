"""Domainless About dialog for ArrayPipe desktop applications."""

from __future__ import annotations

import platform
from typing import ClassVar

import PySide6
from PySide6.QtCore import QSize, Qt, qVersion
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QLabel,
    QVBoxLayout,
)

from arraypipe.application import Application


class AboutApplicationWindow(QDialog):
    """Present active-application identity, links, and runtime version details."""

    object_name_prefix: ClassVar[str] = "about_application"
    brand_logo_size: ClassVar[QSize] = QSize(132, 112)

    def __init__(self, main_window=None, service_adapter=None) -> None:
        super().__init__(main_window)
        self.main_window = main_window
        self.service_adapter = service_adapter
        self.setObjectName(f"{self.object_name_prefix}_window")
        self.setWindowTitle(self.resolve_window_title())
        self.setModal(False)
        self.setMinimumWidth(440)
        self._build_ui()

    def resolve_window_title(self) -> str:
        """Title bar text for the About dialog."""
        return f"About {Application.active().display_name}"

    def application_title(self) -> str:
        """Primary application heading displayed in the dialog."""
        return Application.active().display_name

    def application_version(self) -> str:
        """Version string displayed under the application heading."""
        return Application.active().version

    def brand_pixmap(self, size: QSize) -> QPixmap | None:
        """Optional application mark pixmap rendered above the title."""
        del size
        return None

    def application_description(self) -> str | None:
        """Optional short description shown below the version."""
        return None

    def application_links_html(self) -> str | None:
        """Optional HTML anchor bar rendered above the runtime separator."""
        return None

    def license_line(self) -> str | None:
        """Optional license/copyright line appended to runtime details."""
        return None

    def runtime_info_lines(self) -> tuple[str, ...]:
        """Runtime version and platform details shown below the separator."""
        lines = [
            f"Python {platform.python_version()}",
            f"Qt {qVersion()} · PySide6 {PySide6.__version__}",
            f"{platform.system()} {platform.release()} · {platform.machine()}",
        ]
        license_text = self.license_line()
        if license_text:
            lines.append(license_text)
        return tuple(lines)

    def _build_ui(self) -> None:
        prefix = self.object_name_prefix
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(10)

        pixmap = self.brand_pixmap(self.brand_logo_size)
        if pixmap is not None:
            logo = QLabel(self)
            logo.setObjectName(f"{prefix}_logo")
            logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
            logo.setPixmap(pixmap)
            layout.addWidget(logo)

        title = QLabel(self.application_title(), self)
        title.setObjectName(f"{prefix}_title")
        title_font = QFont(title.font())
        title_font.setPointSize(title_font.pointSize() + 8)
        title_font.setBold(True)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        version = QLabel(f"Version {self.application_version()}", self)
        version.setObjectName(f"{prefix}_version")
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        version.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(version)

        description_text = self.application_description()
        if description_text:
            description = QLabel(description_text, self)
            description.setObjectName(f"{prefix}_description")
            description.setAlignment(Qt.AlignmentFlag.AlignCenter)
            description.setWordWrap(True)
            layout.addWidget(description)

        links_html = self.application_links_html()
        if links_html:
            links = QLabel(links_html, self)
            links.setObjectName(f"{prefix}_links")
            links.setAlignment(Qt.AlignmentFlag.AlignCenter)
            links.setOpenExternalLinks(True)
            layout.addWidget(links)

        separator = QFrame(self)
        separator.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(separator)

        runtime = QLabel("\n".join(self.runtime_info_lines()), self)
        runtime.setObjectName(f"{prefix}_runtime")
        runtime.setAlignment(Qt.AlignmentFlag.AlignCenter)
        runtime.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(runtime)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.setObjectName(f"{prefix}_buttons")
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
