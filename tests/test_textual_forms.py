"""End-to-end Textual Pilot tests for arraypipe.textual (TextualDeclaredForm & TextualHostSwitcher)."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from formbridge.forms.declared_fields import FormPage
from formbridge.remote_host import HostChoiceRow, HostPickerHost
from metaclass_registry import AutoRegisterMeta
from objectstate import ObjectState, set_base_config_type
from textual.app import App, ComposeResult
from zmqruntime.remote_access import DiscoveredPeer, HeldUiProfiles

from formbridge.textual import (
    TextualChoicesEditor,
    TextualDeclaredForm,
    TextualDeclaredMemberGroup,
    TextualHostSwitcher,
)

PHYSICS_PAGE = FormPage("Physics")


class SolvationModel(ABC):
    @abstractmethod
    def tag(self) -> str: ...


@dataclass(frozen=True)
class DryApoSolvation(SolvationModel):
    def tag(self) -> str:
        return "dry"


@dataclass(frozen=True)
class CoupledSolvation(SolvationModel):
    entropy_penalty: float = 0.35
    cutoff_angstrom: float = 3.6

    def tag(self) -> str:
        return "coupled"


@dataclass(frozen=True)
class ForliOlsonSolvation(SolvationModel):
    bond_length_angstrom: float = 1.85
    entropy_penalty: float = 0.20

    def tag(self) -> str:
        return "forli"


class RegisteredSchedule(metaclass=AutoRegisterMeta):
    __registry_key__ = "schedule_key"


class CosineSchedule(RegisteredSchedule):
    schedule_key = "cosine"


class OneCycleSchedule(RegisteredSchedule):
    schedule_key = "one_cycle"


@dataclass
class SampleStudioDoc:
    solvation: Annotated[SolvationModel, PHYSICS_PAGE] = CoupledSolvation()
    schedule_cls: Annotated[type[RegisteredSchedule], PHYSICS_PAGE] = CosineSchedule
    box_xyz: Annotated[tuple[float, float, float] | None, PHYSICS_PAGE] = (12.0, 12.0, 12.0)
    work_dir: Annotated[Path, PHYSICS_PAGE] = Path("/tmp/dqdock_run")


class _StubHost(HostPickerHost):
    def __init__(self, store_dir: Path) -> None:
        self._store = HeldUiProfiles(store_dir)
        self.opened: list[str] = []
        self.asked: list[str] = []

    def profile_store(self) -> HeldUiProfiles:
        return self._store

    def copy_to_clipboard(self, text: str) -> None:
        del text

    def open_host(self, choice: HostChoiceRow) -> None:
        self.opened.append(choice.label())

    def ask_peer_for_profile(self, found: DiscoveredPeer) -> None:
        self.asked.append(found.name)


class _FormHarnessApp(App[None]):
    def __init__(self, state: ObjectState, host: _StubHost) -> None:
        super().__init__()
        self.state = state
        self.form = TextualDeclaredForm(state, page=PHYSICS_PAGE)
        self.switcher = TextualHostSwitcher(host)

    def compose(self) -> ComposeResult:
        yield self.form
        yield self.switcher


def test_textual_declared_form_and_host_switcher_pilot(tmp_path: Path) -> None:
    set_base_config_type(SampleStudioDoc)
    state = ObjectState(SampleStudioDoc())
    host = _StubHost(tmp_path / "profiles")

    async def _run() -> None:
        app = _FormHarnessApp(state, host)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert "solvation.entropy_penalty" in app.form.values
            assert "solvation.cutoff_angstrom" in app.form.values
            assert isinstance(app.form.values["schedule_cls"].editor, TextualChoicesEditor)
            assert app.switcher.host_table.row_count == 1

            state.update_parameter("solvation.entropy_penalty", 0.55)
            await pilot.pause()
            member_groups = list(app.query(TextualDeclaredMemberGroup))
            assert len(member_groups) == 1
            member_groups[0].member_select.value = ForliOlsonSolvation
            await pilot.pause()

            resolved = state.to_resolved_object()
            assert isinstance(resolved.solvation, ForliOlsonSolvation)
            assert resolved.solvation.entropy_penalty == 0.55
            assert "solvation.bond_length_angstrom" in app.form.values
            assert "solvation.cutoff_angstrom" not in app.form.values

            state.update_parameter("solvation", DryApoSolvation())
            await pilot.pause()
            assert isinstance(state.to_resolved_object().solvation, DryApoSolvation)
            assert not any(k.startswith("solvation.") for k in app.form.values)

            box_opt = app.form.values["box_xyz"].editor
            box_opt.member_editor.value = "(16.0, 18.0, 20.0)"  # type: ignore[attr-defined]
            box_opt.finish()
            path_ed = app.form.values["work_dir"].editor
            path_ed.value = "/tmp/campaign_2"  # type: ignore[attr-defined]
            path_ed.finish()
            await pilot.pause()
            final_doc = state.to_resolved_object()
            assert final_doc.box_xyz == (16.0, 18.0, 20.0)
            assert final_doc.work_dir == Path("/tmp/campaign_2")

    asyncio.run(_run())
