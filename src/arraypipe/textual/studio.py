"""Reusable Textual ``SourceDocument`` Studio app (tabbed ``TextualDeclaredForm``s + ``TextualHostSwitcher`` + Python editor)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from formbridge.forms.declared_fields import FormPage
from pycodify import SourceDocument
from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, HorizontalGroup, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Header, Static, TabbedContent, TabPane, TextArea
from textual.widgets._button import ButtonVariant

from arraypipe.studio.controller import (
    EndpointStateHostController,
    SourceDocumentController,
    SourceDocumentStudioUiMixin,
)
from formbridge.textual.declared_form import TextualDeclaredForm
from formbridge.textual.remote_host_switcher import TextualHostSwitcher



class StudioActionButton(Button):
    """Textual ``Button`` bound directly to a zero-arg callable."""

    def __init__(
        self,
        label: str,
        *,
        handler: Callable[[], object],
        id: str | None = None,
        variant: ButtonVariant = "default",
        disabled: bool = False,
    ) -> None:
        super().__init__(label, id=id, variant=variant, disabled=disabled)
        self._handler = handler

    @on(Button.Pressed)
    def _invoke_handler(self, event: Button.Pressed) -> None:
        event.stop()
        self._handler()


class TextualSourceDocumentStudioApp(SourceDocumentStudioUiMixin, App[None]):
    """Reusable Textual Studio app sharing ``SourceDocumentController`` with ``QtSourceDocumentStudioWindow``."""

    CSS = """
    Screen { layout: horizontal; }
    #studio-left { width: 58; border-right: solid $primary; padding: 0 1; }
    #studio-right { width: 1fr; padding: 0 1; }
    #studio-actions { height: 3; margin: 1 0; }
    #studio-status { height: 2; color: $success; }
    #studio-source { height: 1fr; border: solid $accent; }
    """
    BINDINGS = [
        ("ctrl+r", "reset_studio", "Reset"),
        ("ctrl+a", "apply_script", "Apply Script"),
        ("ctrl+h", "toggle_hosts", "Hosts"),
        ("ctrl+q", "quit", "Quit"),
    ]

    def __init__(
        self,
        controller: SourceDocumentController[SourceDocument],
        *,
        pages: Sequence[FormPage],
        title: str = "SourceDocument Studio",
        service_namespace: str = "arraypipe",
        profiles_dir: Path | None = None,
        host_controller: EndpointStateHostController | None = None,
        hosts_widget_id: str = "studio-hosts",
        source_widget_id: str = "studio-source",
        status_widget_id: str = "studio-status",
    ) -> None:
        super().__init__()
        self.title = title
        self.controller = controller
        self._pages = tuple(pages)
        self.host_controller = host_controller or EndpointStateHostController(
            self.controller.state,
            service_namespace=service_namespace,
            profiles_dir=profiles_dir,
        )
        self.page_forms: list[TextualDeclaredForm] = []
        self.host_switcher = TextualHostSwitcher(self.host_controller, id=hosts_widget_id)
        self.host_switcher.display = False
        self.status_banner = Static(
            self.host_controller.last_status,
            id=status_widget_id,
            markup=False,
        )
        self.source_editor = TextArea("", language="python", id=source_widget_id)

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="studio-left"):
                with HorizontalGroup(id="studio-actions"):
                    yield StudioActionButton("Hosts", handler=self.action_toggle_hosts, id="btn-hosts")
                    yield StudioActionButton("Reset", handler=self.action_reset_studio, id="btn-reset")
                    yield StudioActionButton(
                        "Apply Script",
                        handler=self.action_apply_script,
                        id="btn-apply",
                        variant="primary",
                    )
                yield self.host_switcher
                with TabbedContent():
                    self.page_forms = []
                    active_pages = self._pages or (FormPage("Parameters"),)
                    paged = bool(self._pages)
                    for idx, page in enumerate(active_pages):
                        form_widget = TextualDeclaredForm(
                            self.controller.state,
                            page=page if paged else None,
                            id=f"studio-form-page-{idx}",
                        )
                        self.page_forms.append(form_widget)
                        with TabPane(page.title or "Parameters", id=f"studio-tab-{idx}"):
                            with VerticalScroll():
                                yield form_widget
            with Vertical(id="studio-right"):
                yield self.status_banner
                yield self.source_editor
        yield Footer()

    def on_mount(self) -> None:
        self.controller.on_document_changed(self._on_document_updated)
        self.sync_view_from_state()

    def _on_document_updated(self, _doc: SourceDocument) -> None:
        self.sync_view_from_state()
        self.set_status_banner(self.host_controller.last_status)

    def action_toggle_hosts(self) -> None:
        self.host_switcher.display = not self.host_switcher.display
        if self.host_switcher.display:
            self.host_switcher.relist()

    def action_reset_studio(self) -> None:
        self.reset_studio_defaults()

    def action_apply_script(self) -> None:
        self.apply_editor_script()

    def current_script_editor_text(self) -> str:
        return self.source_editor.text

    def set_script_editor_text(self, source: str) -> None:
        if self.source_editor.text != source:
            self.source_editor.load_text(source)

    def set_status_banner(self, message: str) -> None:
        self.status_banner.update(message)

    def on_unmount(self) -> None:
        self.controller.off_document_changed(self._on_document_updated)
