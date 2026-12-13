"""Domainless composition root for an ArrayPipe PyQt GUI's UI bridge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from formbridge.bridge.in_process import (
    UiBridgeOperationTracker,
    UiObjectStateSnapshotProvider,
)
from formbridge.bridge.registry import (
    CompositeUiBridgeProviderSet,
    UiBridgeProviderSetABC,
    UiBridgeRegistrationContext,
    UiBridgeSurfaceRegistry,
)

import arraypipe.qt.services.ui_bridge_dataset_manager  # noqa: F401  (provider set)
import arraypipe.qt.services.ui_bridge_live_overview  # noqa: F401  (provider set)
import arraypipe.qt.services.ui_bridge_pipeline_debug_toolbar  # noqa: F401  (provider set)
import arraypipe.qt.services.ui_bridge_pipeline_editor  # noqa: F401  (provider set)
import arraypipe.qt.services.ui_bridge_windows  # noqa: F401  (provider set)
import pyqt_reactive.bridge.object_state_documents  # noqa: F401  (provider set)

from arraypipe.qt.services.ui_agent_bridge import ArrayPipeUiAgentBridgeService
from arraypipe.session.session import Session


@dataclass(frozen=True, slots=True)
class ArrayPipeUiBridgeCompositionRoot:
    """Build an in-process UI bridge service from registered provider sets."""

    bridge_service_class: ClassVar[type[ArrayPipeUiAgentBridgeService]] = (
        ArrayPipeUiAgentBridgeService
    )

    provider_set: UiBridgeProviderSetABC
    session: Session

    @classmethod
    def for_main_window(cls, main_window) -> ArrayPipeUiBridgeCompositionRoot:
        return cls(
            CompositeUiBridgeProviderSet(
                tuple(
                    provider_set_type.for_main_window(main_window)
                    for provider_set_type in UiBridgeProviderSetABC.__registry__.values()
                    if provider_set_type.compose_for_main_window
                )
            ),
            main_window.session,
        )

    def build_service(self) -> ArrayPipeUiAgentBridgeService:
        snapshot_provider = UiObjectStateSnapshotProvider(
            before_restore=self.session.require_definition_mutation_allowed,
        )
        operation_tracker = UiBridgeOperationTracker()
        registry = UiBridgeSurfaceRegistry()
        registry.register_live_overview_contributor(operation_tracker)
        self.provider_set.register(
            UiBridgeRegistrationContext(
                registry=registry,
                snapshot_provider=snapshot_provider,
            )
        )
        return self.bridge_service_class(
            registry=registry,
            snapshot_provider=snapshot_provider,
            operation_tracker=operation_tracker,
            object_state_mutation_authorizer=(
                self.session.require_definition_mutation_allowed_for_object_scope
            ),
            session=self.session,
        )
