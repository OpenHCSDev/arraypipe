"""Domainless in-process UI bridge and dataset-manager code document execution."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace

from formbridge.bridge.dto import UiActionInvokeRequest
from formbridge.bridge.in_process import (
    UiAgentBridgeService,
    UiCodeDocumentValidationError,
)
from formbridge.bridge.service import serves
from formbridge.contracts import AgentError
from formbridge.services.main_thread_dispatch import MainThreadDispatcher
from pyqt_reactive.services.ui_thread_dispatch import UiThreadDispatcher

from arraypipe.agent.dto.common import SCHEMA_VERSION
from arraypipe.agent.dto.session import (
    SessionEventBatch,
    SessionEventsRequest,
    SessionEventSummary,
)
from arraypipe.agent.dto.ui_bridge import (
    UiSelectedDatasetWorkflowRequest,
    UiSelectedDatasetWorkflowResult,
)
from arraypipe.agent.services.function_catalog_service_base import (
    FunctionCatalogServiceABC,
)
from arraypipe.agent.services.ui_bridge_service import (
    UiBridgeSelectedDatasetWorkflowOperation,
    UiBridgeSessionEventsOperation,
)
from arraypipe.application import Application
from arraypipe.authoring.code_document_validator import (
    DeclarativeCodeDocumentAstValidator,
)
from arraypipe.authoring.ui_identities import (
    DatasetListCodeDocumentIdentity,
    DatasetListStateSurfaceIdentity,
    DatasetListWidgetIdentity,
)
from arraypipe.callable.function_reference import FunctionReference
from arraypipe.session.code_document import (
    DatasetManagerCodeDocumentAuthority,
    DatasetManagerCodeNamespace,
    DatasetManagerDocumentAssignments,
    DatasetManagerOrchestratorCodePayload,
)
from arraypipe.session.session import Session

_ORCHESTRATOR_CODE_DOCUMENT_EXAMPLE = DatasetManagerDocumentAssignments(
    dataset_paths="['/path/to/dataset']",
    global_config="GlobalPipelineConfig(...)",
    per_dataset_configs="{'/path/to/dataset': PipelineConfig(...)}",
    pipeline_data="{'/path/to/dataset': [FunctionStep(...), ...]}",
)


ORCHESTRATOR_CODE_DOCUMENT_PAYLOAD_HINT = (
    "Use the dataset-manager orchestrator code document shape: "
    + "; ".join(
        f"{name} = {getattr(_ORCHESTRATOR_CODE_DOCUMENT_EXAMPLE, name)}"
        for name in DatasetManagerDocumentAssignments.names()
    )
    + ". "
    f"Read {DatasetListCodeDocumentIdentity.require_value()} "
    "for the current template."
)


@dataclass(frozen=True, slots=True)
class CodeDocumentExecutionResult(DatasetManagerOrchestratorCodePayload):
    """Parsed and normalized payload from one declarative UI code document."""

    @classmethod
    def from_payload(
        cls,
        payload: DatasetManagerOrchestratorCodePayload,
    ) -> CodeDocumentExecutionResult:
        return cls(
            dataset_paths=payload.dataset_paths,
            pipeline_data=payload.pipeline_data,
            global_pipeline_config=payload.global_pipeline_config,
            per_dataset_configs=payload.per_dataset_configs,
        )

    @property
    def mutation_scope(self) -> str | None:
        if len(self.dataset_paths) != 1:
            return None
        return self.dataset_paths[0]

    def apply_namespace(self) -> DatasetManagerCodeNamespace:
        return DatasetManagerCodeDocumentAuthority.to_namespace(self)


class UiCodeDocumentSourcePolicy:
    """Validate that MCP-submitted source is declarative code-mode data."""

    allowed_import_roots: frozenset[str] | None = None
    allowed_builtin_references = frozenset(("bool", "bytes", "float", "int", "str"))

    def __init__(
        self,
        function_catalog: FunctionCatalogServiceABC | None = None,
        *,
        allowed_import_roots: frozenset[str] | None = None,
    ) -> None:
        self._function_catalog = function_catalog
        self._allowed_import_roots = allowed_import_roots

    def resolved_allowed_import_roots(self) -> frozenset[str]:
        if self._allowed_import_roots is not None:
            return self._allowed_import_roots
        if self.allowed_import_roots is not None:
            return self.allowed_import_roots
        roots = {"arraypipe"}
        active_app = Application.active_or_none()
        if active_app is not None:
            roots.add(active_app.import_authority().package_name)
        return frozenset(roots)

    def validate(self, source: str) -> tuple[AgentError, ...]:
        try:
            self.prepare(source)
        except UiCodeDocumentValidationError as exc:
            return exc.errors
        return ()

    def prepare(
        self,
        source: str,
    ) -> tuple[ast.Module, DeclarativeCodeDocumentAstValidator]:
        """Validate and retain the exact catalog references admitted by this read."""
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise UiCodeDocumentValidationError(
                (AgentError.from_exception("invalid_python_source", exc),)
            ) from exc

        visitor = DeclarativeCodeDocumentAstValidator(
            allowed_import_roots=self.resolved_allowed_import_roots(),
            allowed_external_value_types=(
                DatasetManagerCodeDocumentAuthority.declared_external_value_types()
            ),
            allowed_builtin_references=self.allowed_builtin_references,
            function_catalog=self._function_catalog,
        )
        visitor.visit(tree)
        if visitor.errors:
            raise UiCodeDocumentValidationError(tuple(visitor.errors))
        return tree, visitor


class CatalogFunctionImportProjection(ast.NodeTransformer):
    """Bind approved pipeline imports through their registry compiler contracts."""

    namespace_key = "__arraypipe_catalog_references__"

    def __init__(
        self,
        bindings: dict[tuple[str, str], FunctionReference],
        key_bindings: dict[str, FunctionReference],
        lookup_names: set[str],
    ) -> None:
        self.bindings = bindings
        self.key_bindings = key_bindings
        self.lookup_names = lookup_names

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Bind a validated ``get_function('<key>')`` to the catalog reference."""
        if isinstance(node.func, ast.Name) and node.func.id in self.lookup_names:
            return ast.copy_location(
                ast.Subscript(
                    value=ast.Name(id=self.namespace_key, ctx=ast.Load()),
                    slice=ast.Constant(value=node.args[0].value),
                    ctx=ast.Load(),
                ),
                node,
            )
        return self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> list[ast.stmt]:
        statements: list[ast.stmt] = []
        for alias in node.names:
            identity = (node.module, alias.name)
            if identity in self.bindings:
                statement = ast.Assign(
                    targets=[ast.Name(id=alias.asname or alias.name, ctx=ast.Store())],
                    value=ast.Subscript(
                        value=ast.Name(id=self.namespace_key, ctx=ast.Load()),
                        slice=ast.Tuple(
                            elts=[ast.Constant(value=part) for part in identity],
                            ctx=ast.Load(),
                        ),
                        ctx=ast.Load(),
                    ),
                )
            else:
                statement = ast.ImportFrom(
                    module=node.module, names=[alias], level=node.level
                )
            statements.append(ast.copy_location(statement, node))
        return statements


class UiCodeDocumentExecutionService:
    """Executes validated code-mode source through existing manager hooks."""

    def __init__(self, source_policy: UiCodeDocumentSourcePolicy | None = None) -> None:
        self._source_policy = source_policy or UiCodeDocumentSourcePolicy()

    def validate_source(self, source: str, operations) -> CodeDocumentExecutionResult:
        tree, validation = self._source_policy.prepare(source)
        projection = CatalogFunctionImportProjection(
            validation.catalog_bindings,
            validation.catalog_key_bindings,
            validation.registry_lookup_names,
        )
        executable = compile(
            ast.fix_missing_locations(projection.visit(tree)),
            "<dataset-manager-code>",
            "exec",
        )
        namespace = DatasetManagerCodeNamespace()
        namespace[projection.namespace_key] = {
            identity: reference.resolve()
            for identity, reference in (
                *projection.bindings.items(),
                *projection.key_bindings.items(),
            )
        }
        with operations.patch_lazy_constructors():
            exec(executable, namespace)

        try:
            payload = DatasetManagerCodeDocumentAuthority.from_namespace(namespace)
        except UiCodeDocumentValidationError:
            raise
        except Exception as exc:
            raise UiCodeDocumentValidationError(
                (
                    AgentError.from_exception(
                        "invalid_orchestrator_code_payload",
                        exc,
                        hint=ORCHESTRATOR_CODE_DOCUMENT_PAYLOAD_HINT,
                    ),
                )
            ) from exc
        return CodeDocumentExecutionResult.from_payload(payload)


class ArrayPipeUiAgentBridgeService(UiAgentBridgeService):
    """Domainless ArrayPipe in-process UI bridge hosting session event streaming."""

    def __init__(
        self,
        *,
        session: Session | None = None,
        dispatcher: MainThreadDispatcher | None = None,
        **kwargs,
    ) -> None:
        super().__init__(dispatcher=dispatcher or UiThreadDispatcher(), **kwargs)
        self._session = session

    @serves(UiBridgeSessionEventsOperation)
    def session_events(self, request: SessionEventsRequest) -> SessionEventBatch:
        """The hosting session's events; the wait runs off the UI thread."""
        if self._session is None:
            raise LookupError("This UI bridge hosts no session.")
        records = self._session.event_log.after(
            request.after_sequence, timeout_seconds=request.timeout_seconds
        )
        return SessionEventBatch(
            events=tuple(
                SessionEventSummary(
                    sequence=record.sequence,
                    kind=record.event.kind,
                    scope_id=record.event.scope_id,
                    message=record.event.message,
                )
                for record in records
            ),
            last_sequence=self._session.event_log.last_sequence,
        )

    @serves(UiBridgeSelectedDatasetWorkflowOperation)
    def selected_dataset_workflow(
        self,
        request: UiSelectedDatasetWorkflowRequest,
    ) -> UiSelectedDatasetWorkflowResult:
        action_result = self.invoke_action(
            UiActionInvokeRequest(
                widget_id=DatasetListWidgetIdentity.require_value(),
                action_id=request.workflow.value,
                selected_scope_ids=request.selected_scope_ids,
                observed_selection_revision_token=(
                    request.observed_selection_revision_token
                ),
                request_token=request.request_token,
                confirmation_requirement=request.confirmation_requirement,
            )
        )
        if not action_result.workflow_status_surface_ids:
            action_result = replace(
                action_result,
                workflow_status_surface_ids=(
                    DatasetListStateSurfaceIdentity.require_value(),
                ),
            )
        return UiSelectedDatasetWorkflowResult(
            schema_version=SCHEMA_VERSION,
            workflow=request.workflow,
            action_result=action_result,
            errors=action_result.errors,
            warnings=action_result.warnings,
        )
