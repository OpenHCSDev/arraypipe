"""Domainless PySide6 QApplication base for ArrayPipe desktop applications."""

from __future__ import annotations

import gc
import logging
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import ClassVar

from objectstate import set_global_config, spawn_thread_with_context
from objectstate.object_state import ObjectState, ObjectStateRegistry
from polystore.base import ensure_storage_registry, storage_registry
from polystore.filemanager import FileManager
from pyqt_reactive.utils.scroll_filter import install_shift_wheel_scrolling
from PySide6 import QtCore
from PySide6.QtCore import qInstallMessageHandler
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.application import Application
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.qt.config import BaseUIConfig, QtGuiRuntimeContext
from arraypipe.qt.main_window import ArrayPipeMainWindow
from arraypipe.qt.services.reactor_providers import register_arraypipe_reactor_providers
from arraypipe.qt.startup_readiness import MainWindowStartupReadiness
from arraypipe.qt.widgets.dataset_manager import ArrayPipeDatasetManagerWidget

logger = logging.getLogger(__name__)


class ArrayPipeQtApp(QApplication):
    """Generic PySide6 QApplication managing global ObjectState and main window lifecycle.

    Applications subclass this class to bind their main window, dataset manager,
    UI config type, branding icon, and optional organization metadata.
    """

    main_window_class: ClassVar[type] = ArrayPipeMainWindow
    dataset_manager_type: ClassVar[type] = ArrayPipeDatasetManagerWidget
    ui_config_type: ClassVar[type[BaseUIConfig]] = BaseUIConfig
    organization_name: ClassVar[str | None] = None
    organization_domain: ClassVar[str | None] = None

    def __init__(
        self,
        argv: list[str],
        *,
        runtime_context: QtGuiRuntimeContext,
    ) -> None:
        super().__init__(argv)

        def _qt_message_handler(msg_type, context, message) -> None:
            del msg_type, context
            if "QTextCursor::setPosition" in message:
                logger.warning("Qt: %s", message)

        qInstallMessageHandler(_qt_message_handler)

        active_app = Application.active()
        self.setApplicationName(active_app.__name__)
        self.setApplicationVersion(active_app.version)
        if self.organization_name is not None:
            self.setOrganizationName(self.organization_name)
        if self.organization_domain is not None:
            self.setOrganizationDomain(self.organization_domain)

        self.runtime_context = runtime_context

        self.function_catalog_service = ZMQFunctionCatalogService(
            lambda: self.runtime_context.ui_config.zmq,
        )

        self.storage_registry = storage_registry
        self.file_manager = FileManager(self.storage_registry)

        self.main_window = None
        self._startup_readiness: MainWindowStartupReadiness | None = None

        self._previous_exception_hook = sys.excepthook
        self.setup_application()

        self._scroll_filter = install_shift_wheel_scrolling(self)
        logger.debug("Installed global Shift+Wheel horizontal scrolling")
        logger.info("%s PySide6 application initialized", active_app.display_name)

    @property
    def ui_config(self) -> BaseUIConfig:
        return self.runtime_context.ui_config

    def application_icon(self) -> QIcon | None:
        """Optional application window icon installed during startup."""
        return None

    def jedi_project_paths(self) -> Iterable[str | Path]:
        """Optional Python paths supplied to FormGenConfig for Jedi completion."""
        return ()

    def setup_application(self) -> None:
        """Setup application-wide services, ObjectState roots, and providers."""

        def init_storage_registry_background() -> None:
            ensure_storage_registry()
            logger.info("Storage registry initialized in background")

        spawn_thread_with_context(
            init_storage_registry_background,
            name="storage-registry-init",
        )
        logger.info("Storage registry initialization started in background")

        set_global_config(GlobalPipelineConfig, self.runtime_context.pipeline_runtime)

        global_state = ObjectState(
            object_instance=self.runtime_context.pipeline_runtime,
            scope_id="",
        )
        ObjectStateRegistry.register(global_state, _skip_snapshot=True)

        ui_state = ObjectState(
            object_instance=self.ui_config,
            scope_id=self.ui_config_type.object_state_scope_id(),
        )
        ObjectStateRegistry.register(ui_state, _skip_snapshot=True)

        logger.info(
            "Global configuration context established for lazy dataclass resolution"
        )

        register_arraypipe_reactor_providers(
            lambda: self.runtime_context.ui_config,
            function_catalog_service=self.function_catalog_service,
            dataset_manager_type=self.dataset_manager_type,
            jedi_project_paths=self.jedi_project_paths(),
        )

        icon = self.application_icon()
        if icon is not None:
            self.setWindowIcon(icon)

        sys.excepthook = self.handle_exception

    def create_main_window(self):
        """Create and connect the application's main window."""
        if self.main_window is None:
            self.main_window = self.main_window_class(
                runtime_context=self.runtime_context,
                function_catalog_service=self.function_catalog_service,
            )
            self.main_window.config_changed.connect(self.on_config_changed)
            self.main_window.ui_config_changed.connect(self.on_ui_config_changed)

        return self.main_window

    def show_main_window(
        self,
        *,
        on_deferred_initialization_complete: Callable[[], None] | None = None,
        on_deferred_initialization_failed: (
            Callable[[BaseException], None] | None
        ) = None,
    ) -> None:
        """Show the main window and schedule its authoritative ready boundary."""
        if self.main_window is None:
            self.create_main_window()

        startup_readiness = MainWindowStartupReadiness(
            self.main_window,
            on_ready=on_deferred_initialization_complete,
            on_failure=on_deferred_initialization_failed,
        )
        self._startup_readiness = startup_readiness
        self.main_window.show()
        self.main_window.raise_()
        self.main_window.activateWindow()

        def _run_deferred_initialization() -> None:
            try:
                self.main_window.deferred_initialization()
                startup_readiness.deferred_initialization_complete()
            except Exception as error:
                startup_readiness.fail(error)

        QtCore.QTimer.singleShot(100, _run_deferred_initialization)

    def on_config_changed(self, new_config: GlobalPipelineConfig) -> None:
        """Handle global pipeline configuration updates."""
        self.runtime_context = self.runtime_context.with_pipeline_runtime(new_config)
        logger.info("Global configuration updated")

    def on_ui_config_changed(self, new_config: BaseUIConfig) -> None:
        """Handle process UI configuration updates."""
        self.runtime_context = self.runtime_context.with_ui_config(new_config)
        logger.info("UI configuration updated")

    def handle_exception(self, exc_type, exc_value, exc_traceback) -> None:
        """Handle uncaught exceptions with a user-visible dialog when possible."""
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger.critical(
            "Uncaught exception",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

        error_msg = f"An unexpected error occurred:\n\n{exc_type.__name__}: {exc_value}"

        if self.main_window:
            QMessageBox.critical(self.main_window, "Unexpected Error", error_msg)
        else:
            raise RuntimeError(
                "Uncaught exception occurred but no main window available for error dialog"
            )

    def run(
        self,
        *,
        on_main_window_ready: Callable[[], None] | None = None,
        on_startup_failure: Callable[[BaseException], None] | None = None,
    ) -> int:
        """Show the main window, run the Qt event loop, and clean up cleanly."""
        startup_complete = False

        def _startup_ready() -> None:
            nonlocal startup_complete
            self.main_window.start_background_services()
            startup_complete = True
            if on_main_window_ready is not None:
                on_main_window_ready()

        def _startup_failed(error: BaseException) -> None:
            if on_startup_failure is not None:
                on_startup_failure(error)
            self.exit(1)

        try:
            self.show_main_window(
                on_deferred_initialization_complete=_startup_ready,
                on_deferred_initialization_failed=_startup_failed,
            )
            exit_code = self.exec()
            self.cleanup()
            return exit_code
        except Exception as error:
            logger.exception("Error during application run")
            if not startup_complete and on_startup_failure is not None:
                on_startup_failure(error)
            self.cleanup()
            return 1

    def cleanup(self) -> None:
        """Clean up application resources and restore sys.excepthook."""
        try:
            logger.info("Starting application cleanup...")
            self.processEvents()

            if self.main_window is not None:
                if not self.main_window.isHidden():
                    self.main_window.close()
                self.main_window.deleteLater()
                self.main_window = None

            self.function_catalog_service.close()
            self.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
            gc.collect()
            logger.info("Application cleanup completed")
        except Exception as error:
            logger.warning("Error during application cleanup: %s", error)
        finally:
            if sys.excepthook == self.handle_exception:
                sys.excepthook = self._previous_exception_hook
