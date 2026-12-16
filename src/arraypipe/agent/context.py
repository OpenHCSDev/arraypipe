"""The services an application's agent capabilities run against."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from arraypipe.agent.path_policy import AgentPathPolicy, AgentPathPolicyError
from arraypipe.agent.profile import AgentProfile
from arraypipe.agent.services.architecture_projection_service import (
    ArchitectureProjectionService,
)
from arraypipe.agent.services.artifact_plan_inspection_service import ArtifactPlanInspectionService
from arraypipe.agent.services.artifact_plan_inspection_summary import (
    ArtifactPlanProjectionService,
)
from arraypipe.agent.services.authoring_context_service import (
    AgentAuthoringContextService,
)
from arraypipe.agent.services.config_service import ConfigService
from arraypipe.agent.services.dataset_inspection_service import DatasetInspectionService
from arraypipe.agent.services.dataset_streaming_service import DatasetStreamingService
from arraypipe.agent.services.endpoint_function_catalog_service import (
    ZMQFunctionCatalogService,
)
from arraypipe.agent.services.endpoint_function_catalog_state import (
    EndpointFunctionCatalogServiceABC,
)
from arraypipe.agent.services.function_catalog_service_base import (
    FunctionCatalogServiceABC,
)
from arraypipe.agent.services.knowledge_base_service import KnowledgeBaseService
from arraypipe.agent.services.local_function_catalog_service import (
    LocalFunctionCatalogService,
)
from arraypipe.agent.services.object_state_field_help_service import (
    ObjectStateFieldHelpService,
)
from arraypipe.agent.services.pipeline_authoring_service import (
    PipelineAuthoringService,
)
from arraypipe.agent.services.runtime_server_service import RuntimeServerService
from arraypipe.agent.services.selected_dataset_service import SelectedDatasetService
from arraypipe.agent.services.ui_bridge_service import ApplicationUiBridgeService
from arraypipe.agent.services.viewer_endpoint_discovery import (
    ViewerEndpointDiscoveryService,
)
from arraypipe.agent.services.viewer_window_service import ViewerWindowService
from arraypipe.config.pipeline_config import GlobalPipelineConfig
from arraypipe.config.zmq_config import CheckoutZMQConfig
from arraypipe.dataset_sources.workspace_metadata_config import workspace_metadata_config
from arraypipe.session.session import Session
from arraypipe.session.session_policies import CallerThread, DatasetAccess, MainThread
from formbridge.bridge.service import UiBridgeService


class AgentPathDatasetAccess(DatasetAccess):
    """An agent session reads and writes only under its path policy's roots."""

    def __init__(self, path_policy: AgentPathPolicy) -> None:
        self._path_policy = path_policy

    def require_readable(self, root: Path) -> Path:
        return self._path_policy.assert_readable(root)

    def initializes_in_place(self, root: Path) -> bool:
        """In place only when the policy and the filesystem both allow it."""

        try:
            dataset_root = self._path_policy.assert_writable(root)
            for destination in workspace_metadata_config().managed_paths(dataset_root):
                self._path_policy.assert_writable(destination)
                # Atomic replacement stages temporary files next to the destination.
                self._path_policy.assert_writable(destination.parent)
        except AgentPathPolicyError:
            return False
        return super().initializes_in_place(dataset_root)

    def require_writable(self, path: Path) -> Path:
        return self._path_policy.assert_writable(path)


class AgentContext:
    """One agent server's services, each built on first use.

    A capability names the service it calls; an application's context
    subclass declares the services its own capabilities need as further
    cached properties. A test or embedding replaces a service by assigning it
    before first use.
    """

    @cached_property
    def artifact_plan_service(self) -> ArtifactPlanInspectionService:
        return ArtifactPlanInspectionService(
            path_policy=self.path_policy,
            config_service=self.config_service,
            projection_service=self.artifact_plan_projection_service,
        )

    def __init__(
        self,
        *,
        path_policy: AgentPathPolicy,
        session_transport_config: CheckoutZMQConfig,
    ) -> None:
        self.path_policy = path_policy
        self.session_transport_config = session_transport_config
        self.main_thread: MainThread = CallerThread()

    @classmethod
    def coerce_optional(cls, candidate: object) -> AgentContext | None:
        """Return ``candidate`` when it is an AgentContext, else None (for test doubles)."""
        return candidate if isinstance(candidate, cls) else None

    def bind_main_thread(self, main_thread: MainThread) -> None:
        """Where the session runs work that touches ObjectState (the MCP main thread)."""

        self.main_thread = main_thread

    @cached_property
    def session(self) -> Session:
        """The headless session every session tool acts on."""

        return AgentProfile.active().session_type(
            transport_config=self.session_transport_config,
            global_config=GlobalPipelineConfig(),
            main_thread=self.main_thread,
            dataset_access=AgentPathDatasetAccess(self.path_policy),
        )

    def execution_endpoint(self) -> CheckoutZMQConfig:
        """The execution server the function catalog talks to, read when the catalog is built.

        The session's transport by default; an application with a GUI that
        publishes its live endpoint overrides this.
        """

        return self.session_transport_config

    @cached_property
    def endpoint_function_catalog(self) -> EndpointFunctionCatalogServiceABC:
        """The function catalog of the execution server at ``execution_endpoint()``."""

        endpoint = self.execution_endpoint()
        return ZMQFunctionCatalogService(lambda: endpoint, path_policy=self.path_policy)

    @cached_property
    def function_catalog(self) -> FunctionCatalogServiceABC:
        return self.endpoint_function_catalog

    @cached_property
    def architecture_service(self) -> ArchitectureProjectionService:
        return ArchitectureProjectionService()

    @cached_property
    def artifact_plan_projection_service(self) -> ArtifactPlanProjectionService:
        return ArtifactPlanProjectionService()

    @cached_property
    def config_service(self) -> ConfigService:
        return ConfigService()

    def create_object_state_field_help_service(
        self, ui_bridge_service: UiBridgeService
    ) -> ObjectStateFieldHelpService:
        """Build typed ObjectState field help against this endpoint's function catalog."""

        return ObjectStateFieldHelpService(ui_bridge_service, self.function_catalog)

    @cached_property
    def knowledge_base_service(self) -> KnowledgeBaseService:
        return KnowledgeBaseService()

    @cached_property
    def runtime_server_service(self) -> RuntimeServerService:
        return RuntimeServerService(path_policy=self.path_policy)

    @cached_property
    def viewer_endpoint_discovery_service(self) -> ViewerEndpointDiscoveryService:
        return ViewerEndpointDiscoveryService()

    @cached_property
    def pipeline_service(self) -> PipelineAuthoringService:
        return PipelineAuthoringService(self.function_catalog, self.config_service)

    @cached_property
    def authoring_context_service(self) -> AgentAuthoringContextService:
        return AgentAuthoringContextService(
            self.function_catalog,
            self.config_service,
            self.knowledge_base_service,
        )

    @cached_property
    def ui_bridge_service(self) -> UiBridgeService:
        return ApplicationUiBridgeService(path_policy=self.path_policy)

    @cached_property
    def object_state_field_help_service(self) -> ObjectStateFieldHelpService:
        return self.create_object_state_field_help_service(self.ui_bridge_service)

    @cached_property
    def viewer_window_service(self) -> ViewerWindowService:
        return ViewerWindowService(path_policy=self.path_policy)

    @cached_property
    def dataset_inspection_service(self) -> DatasetInspectionService:
        return DatasetInspectionService(self.path_policy)

    @cached_property
    def dataset_streaming_service(self) -> DatasetStreamingService:
        return DatasetStreamingService(
            self.dataset_inspection_service,
            self.ui_bridge_service,
        )

    @cached_property
    def selected_dataset_service(self) -> SelectedDatasetService:
        return SelectedDatasetService(
            self.ui_bridge_service,
            self.dataset_inspection_service,
            self.dataset_streaming_service,
        )


class HostedAgentContext(AgentContext):
    """Hosted MCP context backed by a self-contained in-process function catalog."""

    @cached_property
    def function_catalog(self) -> FunctionCatalogServiceABC:
        return LocalFunctionCatalogService()
