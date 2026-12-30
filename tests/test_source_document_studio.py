"""Tests for arraypipe.studio, arraypipe.qt.studio, arraypipe.textual.studio, and TextualDeclaredMemberSequenceGroup."""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Annotated

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from formbridge.connection import EndpointConnectionSpec
from formbridge.forms.declared_fields import FormPage
from pycodify import SourceDocument
from PySide6.QtWidgets import QApplication

from arraypipe.agent.services.config_declarations import AgentConfigDeclaration
from arraypipe.qt.studio import QtSourceDocumentStudioWindow
from arraypipe.studio import SourceDocumentController
from arraypipe.textual import TextualSourceDocumentStudioApp
from formbridge.textual import (
    TextualDeclaredMemberSequenceGroup,
)

MAIN_PAGE = FormPage("Main")
SEQ_PAGE = FormPage("Stages")


class SampleStage(ABC):
    @abstractmethod
    def name(self) -> str: ...


@dataclass(frozen=True, eq=False)
class AlphaStage(SampleStage):
    gain: float = 1.5

    def name(self) -> str:
        return "alpha"


@dataclass(frozen=True, eq=False)
class BetaStage(SampleStage):
    gain: float = 2.0
    passes: int = 3

    def name(self) -> str:
        return "beta"


@dataclass(frozen=True)
class SampleWorkflowDoc(SourceDocument):
    label: Annotated[str, MAIN_PAGE] = "exp1"
    stream_endpoint: Annotated[EndpointConnectionSpec, MAIN_PAGE] = EndpointConnectionSpec(host="127.0.0.1", port=7791)
    stages: Annotated[tuple[SampleStage, ...], SEQ_PAGE] = ()


class SampleDocConfigDecl(AgentConfigDeclaration):
    draftable = False

    @classmethod
    def answer_draftable(cls) -> tuple[type[AgentConfigDeclaration], ...]:
        return ()
    config_name = SampleWorkflowDoc.__name__
    config_type = SampleWorkflowDoc
    aliases = ("sample_doc",)


def test_source_document_studio_qt_textual_and_polymorphic_sequence(tmp_path) -> None:
    assert SampleDocConfigDecl.answer_draftable() == ()

    ctrl = SourceDocumentController(SampleWorkflowDoc)
    app = QApplication.instance() or QApplication([])
    assert app is not None

    qt_win = QtSourceDocumentStudioWindow(
        ctrl,
        pages=(MAIN_PAGE, SEQ_PAGE),
        window_title="Sample Studio",
        profiles_dir=tmp_path,
    )
    edited = qt_win.current_script_editor_text().replace("label = 'exp1'", "label = 'exp2'")
    qt_win.set_script_editor_text(edited)
    assert qt_win.apply_editor_script() is True
    assert ctrl.current_document().label == "exp2"
    qt_win.close()

    async def _run_textual() -> None:
        tx_app = TextualSourceDocumentStudioApp(
            ctrl,
            pages=(MAIN_PAGE, SEQ_PAGE),
            title="Sample Textual Studio",
            profiles_dir=tmp_path,
        )
        async with tx_app.run_test() as pilot:
            await pilot.pause()
            seq_groups = list(tx_app.query(TextualDeclaredMemberSequenceGroup))
            assert len(seq_groups) == 1
            sg = seq_groups[0]
            sg.append_member(AlphaStage)
            await pilot.pause()
            assert len(ctrl.current_document().stages) == 1
            sg.item_forms[0].state.update_parameter("gain", 4.25)
            await pilot.pause()
            assert ctrl.current_document().stages[0].gain == 4.25  # type: ignore[attr-defined]
            sg.change_item_type(0, BetaStage)
            await pilot.pause()
            assert isinstance(ctrl.current_document().stages[0], BetaStage)
            assert ctrl.current_document().stages[0].gain == 4.25

    asyncio.run(_run_textual())
