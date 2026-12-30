"""Textual ``FollowingForm`` view over ``ObjectState``, sharing composite group lifecycle with Qt via ``formbridge``."""

from __future__ import annotations

import inspect
from functools import partial
from collections.abc import Callable, Collection, Iterable, Mapping

from formbridge.animation.flash_coordinator import FlashCoordinator, FlashSurface
from formbridge.forms.declared_fields import DeclaredField, DeclaredViews, FormPage
from formbridge.forms.form_following import (
    FollowedFieldView,
    FollowedGroupView,
    FollowedMemberGroupView,
    FollowedMemberSequenceView,
    FollowedValueView,
    FollowingForm,
)
from formbridge.forms.parameter_info_types import (
    DirectDataclassInfo,
    MemberFamilyInfo,
    MemberFamilySequenceInfo,
    ParameterInfo,
)
from objectstate import ObjectState
from textual import on
from textual.app import ComposeResult
from textual.color import Color
from textual.containers import HorizontalGroup, VerticalGroup
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Button, Select, Static

from arraypipe.textual.editors import TextualValueEditor

class TextualFlashSurface(FlashSurface):
    """Drives ``FlashCoordinator`` RGBA decay overlays on mounted Textual widgets."""

    def __init__(
        self,
        host: Widget,
        *,
        accent_rgb: tuple[int, int, int] = (59, 130, 246),
    ) -> None:
        self._host = host
        self._accent_rgb = accent_rgb
        self._timers: list[Timer] = []
        self.coordinator = FlashCoordinator()
        self._targets: dict[str, Widget] = {}
        self._painted_keys: set[str] = set()
        self.coordinator.register_surface(self)

    def bind_targets(self, targets: Mapping[str, Widget]) -> None:
        removed = self._painted_keys - targets.keys()
        for key in removed & self._targets.keys():
            self.clear_target_flash(self._targets[key])
        self._painted_keys.difference_update(removed)
        self._targets = dict(targets)

    def queue_flash(self, keys: Iterable[str]) -> None:
        self.coordinator.queue_flash_batch(keys)

    def visible_recipients(self, keys: Collection[str]) -> set[tuple[int, str]]:
        return {
            (id(self._targets[key]), key)
            for key in set(keys) & self._targets.keys()
            if self.target_visible(self._targets[key])
        }

    def on_flash_frame(self, active_rgba: Mapping[str, tuple[int, int, int, int]]) -> None:
        finished = self._painted_keys - active_rgba.keys()
        for key in finished & self._targets.keys():
            self.clear_target_flash(self._targets[key])
        self._painted_keys.difference_update(finished)

        for key in active_rgba.keys() & self._targets.keys():
            target = self._targets[key]
            if not self.target_visible(target):
                continue
            rgba = active_rgba[key]
            self.paint_target_rgba(target, rgba)
            self._painted_keys.add(key)
            self.coordinator.acknowledge_painted((id(target), key), key, rgba[3])

    def dispose(self) -> None:
        self.stop_tick()
        for key in tuple(self._painted_keys & self._targets.keys()):
            self.clear_target_flash(self._targets[key])
        self._painted_keys.clear()
        self.coordinator.unregister_surface(self)
        self._targets.clear()

    def color_for_key(self, key: str, default_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
        del key, default_rgb
        return self._accent_rgb

    def schedule_tick(self, interval_ms: int, callback: Callable[[], None]) -> None:
        self.stop_tick()
        if self._host.is_mounted:
            self._timers.append(self._host.set_interval(max(0.016, interval_ms / 1000.0), callback))

    def stop_tick(self) -> None:
        while self._timers:
            self._timers.pop().stop()

    def target_visible(self, target: Widget) -> bool:
        return target.is_mounted and bool(target.display)

    def paint_target_rgba(self, target: Widget, rgba: tuple[int, int, int, int]) -> None:
        if target.is_mounted:
            red, green, blue, alpha = rgba
            target.styles.background = Color(red, green, blue, alpha / 255.0)

    def clear_target_flash(self, target: Widget) -> None:
        if target.is_mounted:
            target.styles.background = None


class TextualDeclaredPart(FollowedFieldView, DeclaredViews, VerticalGroup):
    """One rendered field or nested dataclass group inside ``TextualDeclaredForm``."""

    def set_group_visible(self, visible: bool) -> None:
        self.display = visible


    @classmethod
    def of(
        cls,
        state: ObjectState,
        parent: str,
        *,
        page: FormPage | None = None,
    ) -> list[TextualDeclaredPart]:
        return [
            cls.showing(type(parameter).__mro__)(declared)
            for declared, parameter in FollowedFieldView.for_state(state, parent, page=page)
        ]


class TextualDeclaredRow(TextualDeclaredPart, FollowedValueView, shows=(ParameterInfo,)):
    """Single scalar/choice/optional field row with dirty indicator and refusal notice."""

    changed_mark = " ●"

    def __init__(self, field: DeclaredField) -> None:
        super().__init__(classes="declared-row")
        self.field = field
        self.editor = TextualValueEditor.declared_for(field)
        self.label_widget = Static(field.label, classes="declared-label")
        self.help_widget = Static(field.help, classes="declared-help")
        self.help_widget.display = bool(field.help)
        self.feedback_widget = Static("", classes="declared-feedback")
        self.feedback_widget.display = False

    def compose(self) -> ComposeResult:
        yield self.label_widget
        yield self.help_widget
        yield self.editor
        yield self.feedback_widget

    def mark(self, changed: bool) -> None:
        self.label_widget.update(self.field.label + (self.changed_mark if changed else ""))

    @property
    def refused(self) -> bool:
        return bool(self.feedback_widget.display)

    @on(TextualValueEditor.Feedback)
    def _on_editor_feedback(self, event: TextualValueEditor.Feedback) -> None:
        event.stop()
        self.feedback_widget.update(event.text)
        self.feedback_widget.display = bool(event.text)

    def filter(self, term: str) -> bool:
        shown = super().filter(term)
        self.display = shown
        return shown


class TextualDeclaredGroup(
    FollowedGroupView,
    TextualDeclaredPart,
    shows=(DirectDataclassInfo,),
):
    """Fixed nested dataclass section inside ``TextualDeclaredForm``."""

    def __init__(self, field: DeclaredField) -> None:
        super().__init__(classes="declared-group")
        self.field = field
        self.heading = Static(field.label, classes="declared-group-title")
        self.parts = TextualDeclaredPart.of(field.state, field.path.value)

    def compose(self) -> ComposeResult:
        yield self.heading
        yield from self.parts



class TextualDeclaredMemberGroup(
    FollowedMemberGroupView,
    TextualDeclaredPart,
    shows=(MemberFamilyInfo,),
):
    """Polymorphic ``MemberFamilyInfo`` section: ``Select`` concrete subclass over live child rows."""

    def __init__(self, field: DeclaredField) -> None:
        super().__init__(classes="declared-member-group")
        self.field = field
        self.heading = Static(field.label, classes="declared-group-title")
        opts: list[tuple[str, object]] = list(self.concrete_member_choices())
        self._rendered_member_type: type | None = self.active_member_type()
        initial_val: object = self.selector_value_for(self._rendered_member_type, Select.NULL)
        self.member_select: Select[object] = Select(
            opts,
            value=initial_val,
            allow_blank=self.is_nullable_family(),
        )
        self.children_container = VerticalGroup(classes="declared-member-children")
        self.parts: list[TextualDeclaredPart] = (
            []
            if not self._rendered_member_type
            else TextualDeclaredPart.of(field.state, field.path.value)
        )

    def compose(self) -> ComposeResult:
        yield self.heading
        yield self.member_select
        with self.children_container:
            yield from self.parts


    def sync_member_selector(self, active: type | None) -> None:
        sel_val: object = self.selector_value_for(active, Select.NULL)
        if self.member_select.value != sel_val:
            with self.member_select.prevent(Select.Changed):
                self.member_select.value = sel_val

    def rebuild_member_parts(self) -> None:
        for part in self.parts:
            part.close_nested_states()
        self._rendered_member_type = self.active_member_type()
        self.parts = (
            []
            if not self._rendered_member_type
            else TextualDeclaredPart.of(self.field.state, self.field.path.value)
        )
        self.children_container.display = bool(self.parts)
        if self.children_container.is_mounted:
            self.children_container.remove_children()
            if self.parts:
                self.children_container.mount(*self.parts)

    @on(Select.Changed)
    def _on_member_select_changed(self, event: Select.Changed) -> None:
        if event.select is not self.member_select:
            return
        event.stop()
        if event.value is Select.NULL:
            self.clear_member()
        elif inspect.isclass(event.value):
            self.select_member_type(event.value)


class _SeqActionButton(Button):
    """Compact item-action button inside ``TextualDeclaredMemberSequenceGroup``."""

    def __init__(self, label: str, callback: Callable[[], None], **kwargs: object) -> None:
        super().__init__(label, **kwargs)  # type: ignore[arg-type]
        self._callback = callback

    @on(Button.Pressed)
    def _on_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._callback()


class _SeqItemTypeSelect(Select[object]):
    """Per-item concrete subtype ``Select`` inside ``TextualDeclaredMemberSequenceGroup``."""

    def __init__(
        self,
        options: list[tuple[str, object]],
        current_cls: type,
        on_pick: Callable[[type], None],
    ) -> None:
        super().__init__(options, value=current_cls, allow_blank=False)
        self._on_pick = on_pick

    @on(Select.Changed)
    def _on_changed(self, event: Select.Changed) -> None:
        if event.select is not self:
            return
        event.stop()
        if inspect.isclass(event.value):
            self._on_pick(event.value)


class TextualDeclaredMemberSequenceGroup(
    FollowedMemberSequenceView,
    TextualDeclaredPart,
    shows=(MemberFamilySequenceInfo,),
):
    """Homogeneous ``tuple[MemberFamily, ...]`` / ``list[MemberFamily]`` per-item polymorphic sub-forms."""

    def __init__(self, field: DeclaredField) -> None:
        super().__init__(classes="declared-member-sequence")
        self.field = field
        self.heading = Static(field.label, classes="declared-group-title")
        choices: list[tuple[str, object]] = [(lbl, cls) for lbl, cls in self.member_choices()]
        default_cls: object = choices[0][1] if choices else Select.NULL
        self.add_select: Select[object] = Select(
            choices,
            value=default_cls,
            allow_blank=not bool(choices),
        )
        self.add_button = _SeqActionButton("+ Add", self._on_add_pressed, variant="primary")
        self.items_container = VerticalGroup(classes="declared-sequence-items")
        self.item_forms: list[TextualDeclaredForm] = []
        self._item_states: list[ObjectState] = []
        self._item_callbacks: list[Callable[[set[str]], None]] = []
        self._initial_cards: list[Widget] = self._build_item_cards()

    def compose(self) -> ComposeResult:
        yield self.heading
        with HorizontalGroup(classes="declared-sequence-addbar"):
            yield self.add_select
            yield self.add_button
        with self.items_container:
            yield from self._initial_cards


    def _pick_item_type(self, index: int, member_cls: type) -> None:
        self.change_item_type(index, member_cls)

    def _on_add_pressed(self) -> None:
        if inspect.isclass(self.add_select.value):
            self.append_member(self.add_select.value)

    def _build_item_cards(self) -> list[Widget]:
        items = self.sequence_items()
        choices: list[tuple[str, object]] = [(lbl, cls) for lbl, cls in self.member_choices()]
        cards: list[Widget] = []
        for idx, item in enumerate(items):
            item_state, cb = self.create_bound_item_state(idx)
            self._item_states.append(item_state)
            self._item_callbacks.append(cb)
            sub_form = TextualDeclaredForm(item_state)
            self.item_forms.append(sub_form)
            type_sel = _SeqItemTypeSelect(
                choices,
                type(item),
                partial(self._pick_item_type, idx),
            )
            up_btn = _SeqActionButton("↑", partial(self.move_item, idx, -1), disabled=(idx == 0))
            down_btn = _SeqActionButton(
                "↓",
                partial(self.move_item, idx, 1),
                disabled=(idx + 1 >= len(items)),
            )
            rm_btn = _SeqActionButton("✕", partial(self.remove_item, idx), variant="error")
            toolbar = HorizontalGroup(type_sel, up_btn, down_btn, rm_btn, classes="declared-sequence-toolbar")
            header = Static(f"#{idx + 1} · {type(item).__name__}", classes="declared-group-title")
            cards.append(VerticalGroup(header, toolbar, sub_form, classes="declared-group"))
        return cards

    def rebuild_sequence_items(self) -> None:
        self.detach_sequence_item_states()
        self.item_forms = []
        cards = self._build_item_cards()
        if self.items_container.is_mounted:
            self.items_container.remove_children()
            if cards:
                self.items_container.mount(*cards)
        else:
            self._initial_cards = cards


class TextualDeclaredForm(FollowingForm, VerticalGroup):
    """Textual ``FollowingForm`` widget rendered from an ``ObjectState`` declaration."""

    DEFAULT_CSS = """
    TextualDeclaredForm { height: auto; padding: 0 1; }
    .declared-row { height: auto; margin-bottom: 1; padding: 0 1; }
    .declared-label { text-style: bold; color: $text; }
    .declared-help { color: $text-muted; }
    .declared-feedback { color: $error; text-style: italic; }
    .declared-group, .declared-member-group, .declared-member-sequence {
        height: auto; border: round $primary; padding: 0 1; margin-bottom: 1;
    }
    .declared-group-title { text-style: bold; color: $accent; margin-bottom: 1; }
    .declared-sequence-addbar, .declared-sequence-toolbar { height: 3; }
    TextualDeclaredForm TextArea { height: 6; }
    """

    def __init__(
        self,
        state: ObjectState,
        *,
        page: FormPage | None = None,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        self.state = state
        self.page = page
        self.parts: list[TextualDeclaredPart] = TextualDeclaredPart.of(state, "", page=page)
        self.flash_surface = TextualFlashSurface(self)
        self.build_index()
        self._sync_flash_targets()

    def _sync_flash_targets(self) -> None:
        self.flash_surface.bind_targets(
            {path: row for path, row in self.values.items() if isinstance(row, Widget)}
        )

    def compose(self) -> ComposeResult:
        yield from self.parts

    def on_mount(self) -> None:
        self.follow_state()

    def on_unmount(self) -> None:
        self.leave_state()

    def refresh_structure(self) -> None:
        super().refresh_structure()
        self._sync_flash_targets()

    def values_changed(self, paths: set[str]) -> None:
        super().values_changed(paths)
        changed = paths & self.values.keys()
        if changed:
            self.flash_surface.queue_flash(changed)

    def leave_state(self) -> None:
        super().leave_state()
        self.flash_surface.dispose()
