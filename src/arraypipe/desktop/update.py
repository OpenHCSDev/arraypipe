"""Domainless asynchronous GitHub release checks and desktop update handoff."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from abc import ABC
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

from packaging.version import InvalidVersion, Version
from PySide6.QtCore import QByteArray, QObject, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QMessageBox
from zmqruntime.process_launch import BackgroundProcessLaunchPolicy

from arraypipe.application import Application
from arraypipe.desktop.restart_session import (
    UPDATE_SESSION_ARGUMENT,
    DesktopRestartEnvironment,
    DesktopRestartError,
    DesktopRestartSession,
)
from arraypipe.qt.services.service_adapter import PyQtServiceAdapter

_OFFICIAL_RELEASE_HOST = "github.com"


class DesktopUpdateError(DesktopRestartError):
    """Raised when official release metadata cannot produce a safe update."""


class DesktopUpdateCheckOrigin(ABC):
    """User-visible context that requested one release check."""

    quiet: ClassVar[bool]
    """Only an available update is shown; "up to date" and failures are logged."""

    @classmethod
    def answer_quiet(cls, failure: DesktopUpdateCheckFailure, owner, logger) -> None:
        """Handle a failed update check for this origin."""
        logger.warning(
            "Startup %s update check failed: %s",
            Application.active().display_name,
            failure.message,
        )

    @classmethod
    def handle_on_update_check_completed(cls, owner, update: DesktopUpdate) -> None:
        """Handle an up-to-date completion for this origin."""
        del owner, update


class ExplicitUpdateCheck(DesktopUpdateCheckOrigin):
    """The user asked for the check."""

    quiet = False

    @classmethod
    def answer_quiet(cls, failure: DesktopUpdateCheckFailure, owner, logger) -> None:
        del logger
        app_name = Application.active().display_name
        owner.status_message.emit(f"{app_name} update check failed")
        owner.desktop_update_presenter.show_warning(
            f"{app_name} could not check the official release service.\n\n{failure.message}"
        )

    @classmethod
    def handle_on_update_check_completed(cls, owner, update: DesktopUpdate) -> None:
        app_name = Application.active().display_name
        owner.status_message.emit(f"{app_name} is up to date")
        owner.desktop_update_presenter.show_up_to_date(update)


class StartupUpdateCheck(DesktopUpdateCheckOrigin):
    """The application checked on its own after startup."""

    quiet = True


@dataclass(frozen=True, slots=True)
class DesktopUpdate:
    """One installed-to-release comparison and its verified handoff URL."""

    installed_version: Version
    latest_version: Version
    release_url: str
    handoff_url: str
    has_native_installer: bool

    @property
    def update_available(self) -> bool:
        return self.latest_version > self.installed_version


@dataclass(frozen=True, slots=True)
class DesktopUpdateCheckResult:
    """Successful update check plus the context that requested it."""

    update: DesktopUpdate
    origin: type[DesktopUpdateCheckOrigin]


@dataclass(frozen=True, slots=True)
class DesktopUpdateCheckFailure:
    """Failed update check plus the context that requested it."""

    message: str
    origin: type[DesktopUpdateCheckOrigin]


class DesktopUpdateDialogPresenter:
    """Present update decisions with the application's shared dialog theme."""

    def __init__(
        self,
        dialog_service: PyQtServiceAdapter,
    ) -> None:
        self._dialog_service = dialog_service

    def show_up_to_date(self, update: DesktopUpdate) -> None:
        """Report an explicit check that found no newer stable release."""
        app_name = Application.active().display_name
        self._dialog_service.create_message_box(
            icon=QMessageBox.Icon.Information,
            title=f"{app_name} Updates",
            text=f"{app_name} {update.installed_version} is the latest stable release.",
            buttons=QMessageBox.StandardButton.Ok,
            default_button=QMessageBox.StandardButton.Ok,
        ).exec()

    def confirm_update(self, update: DesktopUpdate) -> bool:
        """Ask before saving, closing, and updating the running environment."""
        app_name = Application.active().display_name
        response = QMessageBox.StandardButton(
            self._dialog_service.create_message_box(
                icon=QMessageBox.Icon.Question,
                title=f"{app_name} Update Available",
                text=(
                    f"{app_name} {update.latest_version} is available "
                    f"(installed: {update.installed_version}).\n\n"
                    f"Install the update now? {app_name} will save the complete working "
                    "session and edit history, close, verify a replacement "
                    "environment, then switch over and restore the session."
                ),
                buttons=(
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel
                ),
                default_button=QMessageBox.StandardButton.Yes,
            ).exec()
        )
        return response == QMessageBox.StandardButton.Yes

    def show_warning(self, message: str) -> None:
        """Report a user-requested update failure."""
        app_name = Application.active().display_name
        self._dialog_service.create_message_box(
            icon=QMessageBox.Icon.Warning,
            title=f"{app_name} Updates",
            text=message,
            buttons=QMessageBox.StandardButton.Ok,
            default_button=QMessageBox.StandardButton.Ok,
        ).exec()


def _resolve_official_release_path(official_release_path: str | None) -> str:
    resolved = (
        Application.active().github_official_release_path()
        if official_release_path is None
        else official_release_path
    )
    if not resolved:
        raise DesktopUpdateError(
            f"{Application.active().display_name} does not declare an official "
            "release repository."
        )
    return resolved


def is_official_release_url(
    url: str,
    *,
    official_release_path: str | None = None,
    asset: bool = False,
) -> bool:
    release_path = _resolve_official_release_path(official_release_path)
    parsed = urlparse(url)
    required_path = f"{release_path}download/" if asset else release_path
    return (
        parsed.scheme == "https"
        and parsed.hostname == _OFFICIAL_RELEASE_HOST
        and parsed.path.startswith(required_path)
        and not parsed.username
        and not parsed.password
    )


def _native_installer_suffix(system_name: str) -> str | None:
    if system_name == "Windows":
        return ".exe"
    if system_name == "Darwin":
        return ".dmg"
    return None


@dataclass(frozen=True)
class _LatestReleaseWirePayload:
    draft: bool | None = None
    prerelease: bool | None = None
    tag_name: str | None = None
    html_url: str | None = None
    assets: list[object] | None = None

    def validated_fields(
        self,
        *,
        official_release_path: str,
    ) -> tuple[str, str, tuple[dict[str, object], ...]]:
        if self.draft is not False or self.prerelease is not False:
            raise DesktopUpdateError(
                "The release service did not return a stable release."
            )
        if not isinstance(self.tag_name, str) or not self.tag_name:
            raise DesktopUpdateError("The latest release has no valid version tag.")
        if not isinstance(self.html_url, str) or not is_official_release_url(
            self.html_url,
            official_release_path=official_release_path,
        ):
            raise DesktopUpdateError(
                "The latest release has no trusted release page."
            )
        assets = (
            tuple(asset for asset in self.assets if isinstance(asset, dict))
            if isinstance(self.assets, list)
            else ()
        )
        return self.tag_name, self.html_url, assets


def parse_latest_release(
    payload: object,
    *,
    installed_version: str,
    system_name: str,
    official_release_path: str | None = None,
) -> DesktopUpdate:
    """Parse an official GitHub latest-release response into a safe handoff."""
    release_path = _resolve_official_release_path(official_release_path)
    if not isinstance(payload, dict):
        raise DesktopUpdateError("The release service returned an invalid response.")
    tag_name, release_url, assets = _LatestReleaseWirePayload(
        draft=payload.get("draft"),
        prerelease=payload.get("prerelease"),
        tag_name=payload.get("tag_name"),
        html_url=payload.get("html_url"),
        assets=payload.get("assets"),
    ).validated_fields(official_release_path=release_path)

    try:
        current = Version(installed_version)
        latest = Version(tag_name.removeprefix("v"))
    except InvalidVersion as exc:
        raise DesktopUpdateError(
            "The release service returned an invalid version."
        ) from exc

    handoff_url = release_url
    has_native_installer = False
    suffix = _native_installer_suffix(system_name)
    if suffix is not None and assets:
        matching_urls = []
        for asset in assets:
            name = asset.get("name")
            download_url = asset.get("browser_download_url")
            if not isinstance(name, str) or not name.casefold().endswith(suffix):
                continue
            if isinstance(download_url, str) and is_official_release_url(
                download_url,
                official_release_path=release_path,
                asset=True,
            ):
                matching_urls.append(download_url)
        if len(matching_urls) == 1:
            handoff_url = matching_urls[0]
            has_native_installer = True

    return DesktopUpdate(
        installed_version=current,
        latest_version=latest,
        release_url=release_url,
        handoff_url=handoff_url,
        has_native_installer=has_native_installer,
    )


class DesktopUpdateService(QObject):
    """Qt-native asynchronous latest-release check and update handoff."""

    check_completed = Signal(object)
    check_failed = Signal(object)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        installed_version: str | None = None,
        system_name: str | None = None,
        release_api_url: str | None = None,
        official_release_path: str | None = None,
        network_manager: QNetworkAccessManager | None = None,
        url_opener: Callable[[QUrl], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        active_app = Application.active()
        self._installed_version = installed_version or active_app.version
        self._system_name = system_name or platform.system()
        self._release_api_url = (
            active_app.github_latest_release_api_url()
            if release_api_url is None
            else release_api_url
        )
        self._official_release_path = (
            active_app.github_official_release_path()
            if official_release_path is None
            else official_release_path
        )
        self._network_manager = network_manager or QNetworkAccessManager(self)
        self._url_opener = url_opener or QDesktopServices.openUrl
        self._active_reply: QNetworkReply | None = None
        self._active_origin: type[DesktopUpdateCheckOrigin] | None = None

    @property
    def is_configured(self) -> bool:
        """Whether the active application declares a release endpoint."""
        return bool(self._release_api_url and self._official_release_path)

    def check_for_updates(
        self,
        origin: type[DesktopUpdateCheckOrigin] = ExplicitUpdateCheck,
    ) -> bool:
        """Start a nonblocking check, returning false if unconfigured or active."""
        if not self.is_configured or self._active_reply is not None:
            return False

        app_name = Application.active().display_name
        request = QNetworkRequest(QUrl(self._release_api_url))
        request.setRawHeader(
            QByteArray(b"Accept"),
            QByteArray(b"application/vnd.github+json"),
        )
        request.setRawHeader(
            QByteArray(b"User-Agent"),
            QByteArray(f"{app_name}/{self._installed_version}".encode("ascii", "ignore")),
        )
        request.setAttribute(
            QNetworkRequest.Attribute.Http2AllowedAttribute,
            False,
        )
        request.setTransferTimeout(15_000)
        reply = self._network_manager.get(request)
        self._active_reply = reply
        self._active_origin = origin
        reply.finished.connect(lambda: self._finish_check(reply))
        return True

    def _finish_check(self, reply: QNetworkReply) -> None:
        if reply is not self._active_reply:
            return
        self._active_reply = None
        origin = self._active_origin
        self._active_origin = None
        if origin is None:
            raise RuntimeError("Active desktop update request has no origin.")
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                raise DesktopUpdateError(reply.errorString())
            payload = json.loads(bytes(reply.readAll()))
            result = parse_latest_release(
                payload,
                installed_version=self._installed_version,
                system_name=self._system_name,
                official_release_path=self._official_release_path,
            )
        except (DesktopUpdateError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self.check_failed.emit(
                DesktopUpdateCheckFailure(message=str(exc), origin=origin)
            )
        else:
            self.check_completed.emit(
                DesktopUpdateCheckResult(update=result, origin=origin)
            )
        finally:
            reply.deleteLater()

    def open_update(self, update: DesktopUpdate) -> bool:
        """Open a previously verified installer or release-page handoff."""
        is_asset = update.has_native_installer
        if not is_official_release_url(
            update.handoff_url,
            official_release_path=self._official_release_path,
            asset=is_asset,
        ):
            raise DesktopUpdateError("Refusing an untrusted update destination.")
        return self._url_opener(QUrl(update.handoff_url))

    def launch_detached_update_worker(
        self,
        *,
        worker_document: Path,
        session: DesktopRestartSession,
        restart_environment: DesktopRestartEnvironment,
        extra_arguments: Sequence[str] = (),
        parent_pid: int | None = None,
    ) -> bool:
        """Launch a detached isolated Python update worker waiting for this GUI to exit."""
        arguments = [
            str(worker_document),
            "--parent-pid",
            str(os.getpid() if parent_pid is None else parent_pid),
            "--session-directory",
            str(session.directory),
            "--restart-executable",
            str(restart_environment.restart_executable),
            "--error-file",
            str(session.update_error_document),
            f"--restore-option={UPDATE_SESSION_ARGUMENT}",
            *extra_arguments,
        ]
        for argument in restart_environment.restart_arguments:
            arguments.append(f"--restart-argument={argument}")
        background_spec = BackgroundProcessLaunchPolicy.current().resolve()
        detached_spec = BackgroundProcessLaunchPolicy.current(detached=True).resolve()
        arguments.extend(
            (
                f"--background-creationflags={background_spec.creationflags}",
                f"--detached-creationflags={detached_spec.creationflags}",
            )
        )
        if background_spec.start_new_session:
            arguments.append("--background-start-new-session")
        if detached_spec.start_new_session:
            arguments.append("--detached-start-new-session")
        try:
            worker_executable = BackgroundProcessLaunchPolicy.current(
                detached=True
            ).python_executable(
                str(restart_environment.worker_python_executable)
            )
            subprocess.Popen(
                [worker_executable, "-I", *arguments],
                close_fds=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **detached_spec.popen_arguments(),
            )
        except OSError:
            return False
        return True
