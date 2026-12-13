"""Viewer streaming lifecycle, context, result, and filename authority."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from hashlib import sha256
from importlib import import_module
from json import dumps
from pathlib import Path
from typing import Any, ClassVar, Self

from polystore.filemanager import FileManager
from polystore.streaming.identity import (
    FixedStreamProducerIdentityKind,
    StreamProducerIdentity,
)
from polystore.streaming.viewer_transport import ViewerStreamProducer
from zmqruntime import ViewerStateManager, get_or_create_viewer
from zmqruntime.config import ZMQConfig
from zmqruntime.queue_tracker import GlobalQueueTrackerRegistry
from zmqruntime.viewer_protocol import ViewerWireMapping

from arraypipe.application import Application
from arraypipe.config.streaming_config_base import StreamingConfig
from arraypipe.execution.viewer_contract_types import StreamingVisualizerProvider
from arraypipe.runtime.viewer.viewer_launch import (
    ViewerGraphicalSessionUnavailableError,
)
from arraypipe.runtime.viewer.viewer_launch_environment import ViewerLaunchContext
from arraypipe.runtime.viewer.viewer_lifecycle import (
    ManagedViewerLifecycleMixin,
    ViewerConnectedExternal,
)
from arraypipe.runtime.viewer.viewer_protocol import ViewerProcessLaunchReuseCheck

_REGISTERED_VISUALIZER_MODULES: set[str] = set()


def _ensure_viewer_visualizers_registered() -> None:
    """Import viewer visualizer modules declared by the active application."""
    for module_name in Application.active().viewer_visualizer_modules:
        if module_name not in _REGISTERED_VISUALIZER_MODULES:
            import_module(module_name)
            _REGISTERED_VISUALIZER_MODULES.add(module_name)

ROI_ARCHIVE_SUFFIX = ".roi.zip"


SOURCE_FILENAME_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class ViewerStreamingContext:
    """Shared viewer/request context for asynchronous streaming operations."""

    viewer: ManagedViewerLifecycleMixin
    config: StreamingConfig
    status_callback: Callable[[str], None]
    error_callback: Callable[[str], None]

    @classmethod
    def for_viewer(
        cls,
        viewer: ManagedViewerLifecycleMixin,
        *,
        config: StreamingConfig,
        status_callback: Callable[[str], None],
        error_callback: Callable[[str], None],
        **extra: Any,
    ) -> Self:
        return cls(
            viewer=viewer,
            config=config,
            status_callback=status_callback,
            error_callback=error_callback,
            **extra,
        )


@dataclass(frozen=True)
class ManualImageStreamProjectionIdentity:
    """Exact route identity for one manually selected source-image set."""

    dataset_root: str
    filenames: tuple[str, ...]

    OUTPUT_KEY: ClassVar[str] = "selected_images"

    def producer_identity(self) -> StreamProducerIdentity:
        """Return the producer identity for this exact selection."""

        canonical_selection = dumps(
            {
                "dataset_root": self.dataset_root,
                "filenames": sorted(self.filenames),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        projection_digest = sha256(canonical_selection.encode("utf-8")).hexdigest()
        return replace(
            StreamProducerIdentity.fixed_output(
                FixedStreamProducerIdentityKind.MANUAL,
                self.OUTPUT_KEY,
            ),
            projection_key=f"{self.OUTPUT_KEY}_{projection_digest}",
        )


@dataclass(frozen=True)
class RoiStreamingRequest(ViewerStreamingContext):
    """Request to stream ROI files to one viewer."""

    roi_filenames: tuple[str, ...]
    component_metadata_by_path: Mapping[str, ViewerWireMapping] = field(
        default_factory=dict
    )
    producer: ViewerStreamProducer | None = None
    require_source_metadata: bool = False


@dataclass(frozen=True)
class ViewerStreamingResult:
    """Synchronous result for one manual viewer streaming request."""

    viewer_type: Enum
    port: int
    display_name: str
    payload_kind: str
    requested_count: int
    streamed_count: int
    streamed_paths: tuple[str, ...]
    messages: tuple[str, ...] = ()

    @classmethod
    def for_request(
        cls,
        request: ViewerStreamingContext,
        *,
        payload_kind: str,
        requested_count: int,
        streamed_paths: tuple[str, ...],
        messages: tuple[str, ...] = (),
    ) -> ViewerStreamingResult:
        """Build a streaming result from its request context and streamed paths."""
        return cls(
            viewer_type=request.config.viewer_family.viewer_type(),
            port=request.viewer.port,
            display_name=request.config.viewer_family.display_name,
            payload_kind=payload_kind,
            requested_count=requested_count,
            streamed_count=len(streamed_paths),
            streamed_paths=streamed_paths,
            messages=messages,
        )


class StreamingViewerLifecycle(StreamingVisualizerProvider):
    """Shared lifecycle entrypoint for manual and orchestrated viewer streaming."""

    @staticmethod
    def get_or_create_visualizer(
        *,
        filemanager: FileManager,
        config: StreamingConfig,
        visualizer_config=None,
        transport_config: ZMQConfig | None = None,
        fresh: bool = True,
        ready_timeout: float = 30.0,
        launch_context: ViewerLaunchContext | None = None,
    ) -> ManagedViewerLifecycleMixin:
        resolved_transport_config = (
            Application.active().zmq_config
            if transport_config is None
            else transport_config
        )
        resolved_launch_context = (
            launch_context or ViewerLaunchContext.inherited_graphical_session()
        )
        registry = GlobalQueueTrackerRegistry()
        registry.get_or_create_tracker(config.port, config.viewer_family.wire_value)
        manager = ViewerStateManager.get_instance()

        if fresh:
            manager.release_viewer(
                config.viewer_family.wire_value,
                config.port,
                stop=True,
                force=True,
            )
        created_viewer: ManagedViewerLifecycleMixin | None = None

        def create_viewer() -> ManagedViewerLifecycleMixin:
            nonlocal created_viewer
            created_viewer = StreamingViewerLifecycle._create_managed_visualizer(
                filemanager=filemanager,
                config=config,
                visualizer_config=visualizer_config,
                transport_config=resolved_transport_config,
                launch_context=resolved_launch_context,
            )
            if not fresh and created_viewer.existing_viewer_is_ready():
                created_viewer.lifecycle = ViewerConnectedExternal
            return created_viewer

        try:
            viewer, _created = get_or_create_viewer(
                viewer_type=config.viewer_family.wire_value,
                port=config.port,
                factory=create_viewer,
                wait_for_ready=True,
                ready_timeout=ready_timeout,
                reuse_admission=ViewerProcessLaunchReuseCheck(
                    config.viewer_process_launch_config()
                ),
            )
        except ViewerGraphicalSessionUnavailableError:
            raise
        except Exception as exc:
            if created_viewer is not None:
                raise created_viewer.detached_launch_request().failure(exc) from exc
            raise
        return viewer

    @staticmethod
    def _create_managed_visualizer(
        *,
        filemanager: FileManager,
        config: StreamingConfig,
        visualizer_config,
        transport_config: ZMQConfig,
        launch_context: ViewerLaunchContext,
    ) -> ManagedViewerLifecycleMixin:
        del visualizer_config
        _ensure_viewer_visualizers_registered()
        visualizer_cls = ManagedViewerLifecycleMixin.for_viewer_family(
            config.viewer_family
        )
        viewer = visualizer_cls(
            filemanager=filemanager,
            runtime_config=config.viewer_runtime_config(transport_config),
        )
        viewer.configure_launch_context(launch_context)
        return viewer


StreamingViewerLifecycle.activate()


class StreamingSourceFilenameAuthority:
    """Resolve source-image filename candidates for streamed viewer artifacts."""

    @staticmethod
    def roi_artifact_stem(filename: str) -> str:
        name = Path(filename).name
        if name.lower().endswith(ROI_ARCHIVE_SUFFIX):
            return name[: -len(ROI_ARCHIVE_SUFFIX)]
        return Path(name).stem

    @classmethod
    def source_filename_candidates_for_roi(cls, filename: str) -> tuple[str, ...]:
        """Return plausible source-image names for an analysis ROI artifact."""
        candidates: list[str] = []

        def add(value: str) -> None:
            if value and value not in candidates:
                candidates.append(value)

        name = Path(filename).name
        stem = cls.roi_artifact_stem(name)
        add(name)
        add(stem)

        bases = [stem]
        for pattern in (
            r"^(?P<base>.+)_step\d+_rois$",
            r"^(?P<base>.+)_step\d+$",
            r"^(?P<base>.+)_rois$",
        ):
            match = re.match(pattern, stem)
            if match:
                bases.append(match.group("base"))

        parts = stem.split("_")
        for end in range(len(parts) - 1, 0, -1):
            bases.append("_".join(parts[:end]))

        for base in bases:
            add(base)
            if not Path(base).suffix:
                for extension in SOURCE_FILENAME_EXTENSIONS:
                    add(f"{base}{extension}")

        return tuple(candidates)

    @staticmethod
    def source_filename_candidates_for_image(filename: str) -> tuple[str, ...]:
        name = Path(filename).name
        if filename == name:
            return (name,)
        return (filename, name)
