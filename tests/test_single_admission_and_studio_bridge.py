"""Tests for single-admission ZMQExecutionServer hooks, SourceDocument normalization, and Tools-menu Studio registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pytest
from formbridge.services.window_code_document import (
    WindowCodeDocument,
    WindowCodeDocumentDriver,
)
from pycodify import SourceDocument
from pyqt_reactive.services.window_manager import WindowManager
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from arraypipe.application import Application, InstalledDistribution
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.orchestrator.compiled_invocation import CompiledBundleInvocation
from arraypipe.qt.app import CodeDocumentNormalizationStrategy
from arraypipe.qt.installed_smoke import build_parser
from arraypipe.qt.services.embedded_code_documents import (
    EmbeddedCodeDocumentRegistrationABC,
)
from arraypipe.runtime.zmq.zmq_compilation import ZMQCompilationRequest
from arraypipe.orchestrator.compiled_invocation import CompiledInvocation
from arraypipe.runtime.zmq.zmq_execution_server import (
    ZMQExecutionContext,
    ZMQExecutionServer,
)


@dataclass(frozen=True)
class _SampleStudioDocument(SourceDocument):
    learning_rate: float = 1e-3
    epochs: int = 4


class _SampleCodeDriver(WindowCodeDocumentDriver[_SampleStudioDocument]):
    def __init__(self) -> None:
        self._doc = _SampleStudioDocument()

    def read_document(self, clean: bool = True) -> WindowCodeDocument[_SampleStudioDocument]:
        del clean
        return WindowCodeDocument(
            title="Sample Studio",
            source=self._doc.to_source(),
            declaration_type=_SampleStudioDocument,
        )

    def validate_source(self, source: str) -> None:
        _SampleStudioDocument.from_source(source)

    def apply_source(self, source: str) -> None:
        self._doc = _SampleStudioDocument.from_source(source)


class _SampleStudioWindow(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._driver = _SampleCodeDriver()

    def code_document_driver(self) -> WindowCodeDocumentDriver[_SampleStudioDocument]:
        return self._driver


def test_default_launcher_module_and_qt_smoke_default_app() -> None:
    class _MinimalApp(Application):
        name = "minimal_default_launcher_app"
        package_name = "arraypipe"
        display_name = "Minimal App"
        version = "0.1.0"
        distribution = InstalledDistribution("arraypipe")
        function_library_package = "arraypipe.mcp"
        native_function_package = "arraypipe.mcp"

    assert (
        _MinimalApp.execution_launcher_module
        == "arraypipe.runtime.zmq.function_catalog_server"
    )
    parsed = build_parser().parse_args(
        ["--forbid-import-root", "/tmp/nonexistent", "--evidence-directory", "/tmp/ev"]
    )
    assert parsed.qt_app == "arraypipe.qt.app:ArrayPipeQtApp"


def test_source_document_normalization_strategy_roundtrips_pycodify_document() -> None:
    strategy = CodeDocumentNormalizationStrategy.for_declaration_type(_SampleStudioDocument)
    raw = "epochs = 9\n\nlearning_rate = 0.05\n"
    normalized = strategy.normalize_source(
        raw,
        declaration_type=_SampleStudioDocument,
        clean_mode=True,
    )
    reparsed = _SampleStudioDocument.from_source(normalized)
    assert reparsed == _SampleStudioDocument(learning_rate=0.05, epochs=9)


def test_tools_menu_studio_registration_is_lazy_and_registers_code_driver() -> None:
    _ = QApplication.instance() or QApplication([])
    constructed: list[_SampleStudioWindow] = []
    scope_key = "test_lazy_studio_window_scope"

    class _LazyStudioRegistration(EmbeddedCodeDocumentRegistrationABC):
        scope_id = scope_key
        tools_menu_action_text = "&Sample Studio..."

        @classmethod
        def window_for_main_window(cls, main_window: object) -> QWidget:
            del main_window
            win = _SampleStudioWindow()
            constructed.append(win)
            return win

    try:
        host = QWidget()
        # Eager embedded pass must NOT construct a Tools-menu Studio window
        _LazyStudioRegistration.register_for_main_window(host)
        assert constructed == []

        menu = QMenu(host)
        EmbeddedCodeDocumentRegistrationABC.populate_tools_menu_for_all(host, menu)
        labels = [act.text() for act in menu.actions() if not act.isSeparator()]
        assert "&Sample Studio..." in labels

        opened = _LazyStudioRegistration.show_for_main_window(host)
        assert len(constructed) == 1
        driver = WindowManager._code_document_drivers.get(scope_key)
        assert driver is opened.code_document_driver()
        driver.apply_source(
            _SampleStudioDocument(learning_rate=0.02, epochs=7).to_source()
        )
        assert "epochs = 7" in driver.read_document().source
    finally:
        EmbeddedCodeDocumentRegistrationABC.__registry__.pop(scope_key, None)
        if constructed:
            WindowManager.unregister(scope_key, constructed[0])
            constructed[0].close()


def test_single_admission_invocation_compiler_executes_once(tmp_path: Path) -> None:
    admissions: list[Path] = []

    class _SingleAdmissionServer(ZMQExecutionServer):
        def admit_execution_request(self, request_context: ZMQExecutionContext) -> Path:
            out_dir = tmp_path / "run_once"
            out_dir.mkdir(parents=True, exist_ok=False)
            admissions.append(out_dir)
            return out_dir

        def compile_admitted_invocation(
            self,
            compilation: ZMQCompilationRequest,
            *,
            request_context: ZMQExecutionContext,
            admitted: object,
        ):
            assert admitted == tmp_path / "run_once"
            assert len(admissions) == 1
            return CompiledBundleInvocation(compilation.compile_bundle())

    assert (
        _SingleAdmissionServer.compile_admitted_invocation
        is not ZMQExecutionServer.compile_admitted_invocation
    )
    server = object.__new__(_SingleAdmissionServer)
    admitted = server.admit_execution_request(None)
    assert admitted == tmp_path / "run_once"
    with pytest.raises(FileExistsError):
        server.admit_execution_request(None)
