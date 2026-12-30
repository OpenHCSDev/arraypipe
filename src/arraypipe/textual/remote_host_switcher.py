"""Inline Textual host switcher, address entry, and nominal remediation controls."""

from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.containers import HorizontalGroup, VerticalGroup
from textual.widgets import Button, DataTable, Input, Static

from formbridge.remote_host import (
    BoundRemediationOption,
    HostAddressEntry,
    HostConnectDecision,
    HostListing,
    HostPickerHost,
    HostPickerRow,
    host_switcher_discovery_prompt,
    host_switcher_failure_prompt,
)


class TextualHostAddress(HostAddressEntry, Input):
    """Manual remote host entry combining ``HostAddressEntry`` with Textual ``Input``."""

    def __init__(self, host: HostPickerHost, *, id: str | None = None) -> None:
        super().__init__(placeholder=self.address_placeholder, id=id)
        self._host = host

    def typed_address(self) -> str:
        return self.value

    def clear_address(self) -> None:
        self.value = ""

    @on(Input.Submitted)
    def _on_address_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.submit_address(self._host)


class _RemediationButton(Button):
    """Textual ``Button`` invoking a bound ``BoundRemediationOption``."""

    def __init__(self, option: BoundRemediationOption) -> None:
        super().__init__(option.label, variant="warning")
        self.option = option
        self.tooltip = option.description

    @on(Button.Pressed)
    def _on_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self.option.trigger()


class TextualHostSwitcher(HostListing, VerticalGroup):
    """Inline Textual ``HostListing`` widget with live peer rows and nominal remediation."""

    DEFAULT_CSS = """
    TextualHostSwitcher { height: auto; border: round $primary; padding: 0 1; }
    #host-switcher-prompt { color: $text-muted; height: auto; }
    #host-switcher-table { height: 7; }
    #host-remediation-box { height: auto; border: solid $warning; padding: 0 1; }
    """

    def __init__(self, host: HostPickerHost, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._host = host
        self._rows: tuple[HostPickerRow, ...] = ()
        self.prompt_label = Static(self.initial_prompt, id="host-switcher-prompt", markup=False)
        self.host_table: DataTable[str] = DataTable(id="host-switcher-table", cursor_type="row")
        self.address_input = TextualHostAddress(host, id="host-switcher-address")
        self.remediation_summary = Static("", id="host-remediation-summary", markup=False)
        self.remediation_actions = HorizontalGroup(id="host-remediation-actions")
        self.remediation_box = VerticalGroup(
            self.remediation_summary,
            self.remediation_actions,
            id="host-remediation-box",
        )
        self.remediation_box.display = False

    def compose(self) -> ComposeResult:
        yield self.prompt_label
        yield self.host_table
        yield self.remediation_box
        yield self.address_input

    def on_mount(self) -> None:
        self.host_table.add_columns("Host", "Action")
        self.relist()

    def picker_host(self) -> HostPickerHost:
        return self._host

    def show_rows(self, rows: tuple[HostPickerRow, ...]) -> None:
        self._rows = rows
        if not self.host_table.columns:
            return
        self.host_table.clear()
        for idx, row in enumerate(rows):
            actions = row.held_actions(self)
            action_text = actions[0].title if actions else ""
            self.host_table.add_row(row.label(), action_text, key=str(idx))

    @on(DataTable.RowSelected)
    def _on_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table is not self.host_table:
            return
        event.stop()
        if 0 <= event.cursor_row < len(self._rows):
            self._rows[event.cursor_row].chosen(self._host)

    def say_discovery(self, found_count: int) -> None:
        self.prompt_label.update(host_switcher_discovery_prompt(found_count))

    def say_failure(self, reason: str) -> None:
        self.prompt_label.update(host_switcher_failure_prompt(reason))

    def clear_remediation(self) -> None:
        self.remediation_summary.update("")
        if self.remediation_actions.is_mounted:
            self.remediation_actions.remove_children()
        self.remediation_box.display = False

    def present_connect_decision(self, decision: HostConnectDecision) -> None:
        self.clear_remediation()
        self.remediation_summary.update(decision.summary)
        self.remediation_box.display = True
        if self.remediation_actions.is_mounted:
            buttons = [_RemediationButton(opt) for opt in decision.options]
            if buttons:
                self.remediation_actions.mount(*buttons)


    def listed_rows(self) -> tuple[HostPickerRow, ...]:
        """Return currently listed ``HostPickerRow`` entries (1:1 parity with ``QtHostSwitcher``)."""
        return self._rows

    def activate_row_at(self, index: int) -> None:
        """Activate row ``index`` directly (1:1 parity with ``QtHostSwitcher``)."""
        if 0 <= index < len(self._rows):
            self._rows[index].chosen(self._host)

