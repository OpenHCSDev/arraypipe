"""Textual ``DeclaredViews`` editor family backed by ``formbridge.forms.value_editing``."""

from __future__ import annotations

from enum import Enum
from pathlib import PurePath
from typing import Optional

from formbridge.forms.declared_fields import DeclaredField, Multiline
from formbridge.forms.value_editing import (
    BooleanEditing,
    ChoicesEditing,
    ControlConstruction,
    EnumEditing,
    LineEditing,
    MultilineEditing,
    OptionalEditing,
    SelectEditing,
    ValueEditing,
)
from python_introspect import AnnotationChoices
from textual import events, on
from textual.containers import HorizontalGroup
from textual.message import Message
from textual.validation import Function
from textual.widget import Widget
from textual.widgets import Checkbox, Input, Select, TextArea
from textual.widgets._input import InputType


class TextualValueEditor(ControlConstruction, Widget):
    """Base Textual ``DeclaredViews`` editor binding one ``DeclaredField`` to a standard Textual widget."""

    class Feedback(Message):
        """Transient validation refusal emitted to the enclosing ``TextualDeclaredRow``."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def is_live(self) -> bool:
        return self.is_mounted

    def bind_control(self) -> None:
        pass

    def display_feedback(self, text: str) -> None:
        if self.is_mounted:
            self.post_message(self.Feedback(text))

    def clear_feedback(self, text: str = "") -> None:
        del text
        if self.is_mounted:
            self.post_message(self.Feedback(""))


class TextualBoolEditor(BooleanEditing, TextualValueEditor, Checkbox, shows=(bool,)):
    """Boolean ``Checkbox`` editor."""

    def control_arguments(self) -> dict[str, object]:
        return {"value": bool(self.field.value)}

    @on(Checkbox.Changed)
    def _on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        self.send(bool(event.value))

    def paint_checked(self, checked: bool) -> None:
        current = bool(Checkbox.value.__get__(self, type(self)))
        if current != checked:
            with self.prevent(Checkbox.Changed):
                Checkbox.value.__set__(self, checked)


class TextualLineEditor(
    LineEditing,
    TextualValueEditor,
    Input,
    shows=(int, float, str, PurePath, tuple, list),
):
    """Unified ``Input`` line editor across scalar, ``Path``, and inline sequence fields."""

    def _input_kind(self) -> InputType:
        target = self.target_type()
        if target is int:
            return "integer"
        if target is float:
            return "number"
        return "text"

    def control_arguments(self) -> dict[str, object]:
        return {
            "placeholder": self.field.placeholder,
            "type": self._input_kind(),
            "validators": [Function(self.acceptable, "Invalid value")],
        }

    def on_mount(self) -> None:
        self.paint()

    def read_text(self) -> str:
        raw: object = Input.value.__get__(self, type(self))
        return str(raw)

    @on(Input.Submitted)
    def _on_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        self.finish()

    def _on_blur(self, event: events.Blur) -> None:
        super()._on_blur(event)
        self.finish()

    def paint(self) -> None:
        target = self.editable_text()
        if self.read_text() != target:
            with self.prevent(Input.Changed):
                Input.value.__set__(self, target)


class TextualMultilineEditor(MultilineEditing, TextualValueEditor, TextArea, shows=(Multiline,)):
    """Multi-line ``TextArea`` editor."""

    def control_arguments(self) -> dict[str, object]:
        return {"text": str(self.field.value or "")}

    @on(TextArea.Changed)
    def _on_textarea_changed(self, event: TextArea.Changed) -> None:
        event.stop()
        self.send(self.text)

    def paint(self) -> None:
        target = str(self.field.value or "")
        if self.text != target:
            with self.prevent(TextArea.Changed):
                self.load_text(target)


class TextualSelectEditor(SelectEditing, TextualValueEditor, Select[object]):
    """Shared ``Select`` dropdown editor."""

    def control_arguments(self) -> dict[str, object]:
        opts = list(self.options())
        self._installed_options: list[tuple[str, object]] = opts
        current = self.field.value
        has_current = any(val == current for _, val in opts)
        return {
            "options": opts,
            "value": current if has_current else Select.NULL,
            "allow_blank": not has_current,
        }

    def displayed_options(self) -> list[tuple[str, object]]:
        return list(self._installed_options)

    @on(Select.Changed)
    def _on_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        if event.value is not Select.NULL:
            self.send(event.value)

    def paint(self) -> None:
        opts = list(self.options())
        self._installed_options = opts
        current = self.field.value
        with self.prevent(Select.Changed):
            self.set_options(opts)
            if any(val == current for _, val in opts):
                self.value = current


class TextualChoicesEditor(ChoicesEditing, TextualSelectEditor, shows=(AnnotationChoices,)):
    """``AnnotationChoices`` dropdown editor."""


class TextualEnumEditor(EnumEditing, TextualSelectEditor, shows=(Enum,)):
    """``Enum`` dropdown editor."""


class TextualOptionalEditor(OptionalEditing, TextualValueEditor, HorizontalGroup, shows=(Optional,)):
    """Nullable ``T | None`` wrapper pairing a presence checkbox with the inner ``TextualValueEditor``."""

    def control_arguments(self) -> dict[str, object]:
        self._toggle = Checkbox()
        self._inner = TextualValueEditor.declared_for(self.field.member)
        return {}

    def on_mount(self) -> None:
        self.paint()

    def compose(self):
        yield self._toggle
        yield self._inner

    @property
    def member_editor(self) -> ValueEditing:
        return self._inner

    def set_member_shown(self, held: bool) -> None:
        self._inner.display = held

    def paint_held(self, held: bool) -> None:
        if bool(self._toggle.value) != held:
            with self._toggle.prevent(Checkbox.Changed):
                self._toggle.value = held

    @on(Checkbox.Changed)
    def _on_presence_toggled(self, event: Checkbox.Changed) -> None:
        if event.checkbox is not self._toggle:
            return
        event.stop()
        self.change_held(bool(event.value))

