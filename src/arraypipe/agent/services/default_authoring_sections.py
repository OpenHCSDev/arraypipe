"""Domainless default authoring-context sections shared by all ArrayPipe applications."""

from __future__ import annotations

import arraypipe.agent.capabilities  # noqa: F401  (registers kernel capabilities referenced by sections)
import arraypipe.agent.authoring_capabilities  # noqa: F401  (registers kernel capabilities referenced by sections)
import arraypipe.agent.runtime_server_capabilities  # noqa: F401  (registers kernel capabilities referenced by sections)
import arraypipe.agent.function_catalog_capabilities  # noqa: F401  (registers kernel capabilities referenced by sections)
import arraypipe.agent.knowledge_capabilities  # noqa: F401  (registers kernel capabilities referenced by sections)
import arraypipe.agent.capability_invocations  # noqa: F401  (registers kernel capabilities referenced by sections)
import arraypipe.agent.ui_bridge_capabilities  # noqa: F401  (registers UI bridge capabilities referenced by sections)
from arraypipe.agent.authoring_context_declarations import AuthoringContextDeclaration
from arraypipe.agent.capability_declarations import agent_capabilities
from arraypipe.agent.dto.config import ConfigSchema
from arraypipe.agent.profile import AgentProfile
from arraypipe.agent.services.authoring_context_service import (
    AgentAuthoringContextService,
    AuthoringContextSection,
    StaticAuthoringContextSection,
)
from arraypipe.application import Application
from arraypipe.authoring.session.operations import SessionOperation
from arraypipe.authoring.session.operations.application import RestartApplication
from arraypipe.authoring.session.operations.datasets import DatasetWorkflowOperation
from arraypipe.authoring.ui_identities import (
    DatasetListCodeDocumentIdentity,
    DatasetListStateSurfaceIdentity,
    PipelineDebugSessionStateSurfaceIdentityDeclaration,
)
from arraypipe.session.code_document import DatasetManagerDocumentAssignments
from arraypipe.agent.authoring_context_declarations import (
    AuthoringContextRoute,
)


class PipelineSystemModelContext(AuthoringContextDeclaration):
    """Sections that explain the FunctionStep/config/compiler model."""

class RuntimeUiCoordinationContext(AuthoringContextDeclaration):
    """Sections that explain UI-visible execution versus headless execution."""

class StateCodeRoundtripContext(AuthoringContextDeclaration):
    """Sections that explain ObjectState and code-document round trips."""

class CustomFunctionRuntimeContext(AuthoringContextDeclaration):
    """Sections that explain runtime callable and artifact semantics."""

class SourceBindingWorkflowContext(AuthoringContextDeclaration):
    """Sections that explain source bindings and virtual workspaces."""

class PipelineAuthoringRulesContext(AuthoringContextDeclaration):
    """Sections that describe pipeline authoring syntax and schema hints."""

class CustomFunctionAuthoringRulesContext(AuthoringContextDeclaration):
    """Sections that describe custom function authoring and registration."""

class FirstUseWorkflowContext(AuthoringContextDeclaration):
    """Sections for contextless first-use MCP onboarding."""

class UiVisibleWorkflowContext(AuthoringContextDeclaration):
    """Sections for workflows that must be visible in the running UI."""

class HeadlessExecutionContext(AuthoringContextDeclaration):
    """Sections for direct orchestrator compile/run sessions."""

class DebuggingWorkflowContext(AuthoringContextDeclaration):
    """Sections for compiled-plan and paused-runtime diagnosis."""

class ObjectStateEditingContext(AuthoringContextDeclaration):
    """Sections for typed ObjectState inspection and mutation."""

class FirstUseAuthoringContext(FirstUseWorkflowContext):
    kind = "first_use"
    route = AuthoringContextRoute(
        title="Choose a workflow",
        use_when=(
            "you are starting or resuming work and need to choose the state owner "
            "or next workflow"
        ),
    )

class UiVisibleWorkflowAuthoringContext(
    RuntimeUiCoordinationContext,
    StateCodeRoundtripContext,
    UiVisibleWorkflowContext,
):
    kind = "ui_visible_workflow"
    route = AuthoringContextRoute(
        title="Work in the running desktop UI",
        use_when=(
            "the user asks to open, show, continue, or edit work in the visible "
            "desktop application"
        ),
    )

class PipelineAuthoringContext(
    PipelineSystemModelContext,
    PipelineAuthoringRulesContext,
):
    kind = "pipeline"
    route = AuthoringContextRoute(
        title="Author or revise a typed pipeline",
        use_when=(
            "the sources are understood and the next task is choosing functions, "
            "axes, grouping, configuration, or artifact contracts"
        ),
    )

class CustomFunctionAuthoringContext(
    CustomFunctionRuntimeContext,
    CustomFunctionAuthoringRulesContext,
):
    kind = "custom_function"
    route = AuthoringContextRoute(
        title="Author a custom processing function",
        use_when=(
            "the required operation is not already in the function registry or "
            "needs a typed custom artifact contract"
        ),
    )

class HeadlessExecutionAuthoringContext(
    PipelineSystemModelContext,
    HeadlessExecutionContext,
):
    kind = "headless_execution"
    route = AuthoringContextRoute(
        title="Compile and execute headlessly",
        use_when=(
            "a reviewed pipeline should run without becoming selected or editable "
            "in the desktop UI"
        ),
    )

class DebuggingAuthoringContext(DebuggingWorkflowContext):
    kind = "debugging"
    route = AuthoringContextRoute(
        title="Diagnose compiled and runtime behavior",
        use_when=(
            "a compile, execution, step output, runtime value, or artifact must "
            "be inspected at its owning boundary"
        ),
    )

class ObjectStateEditingAuthoringContext(
    StateCodeRoundtripContext,
    ObjectStateEditingContext,
):
    kind = "objectstate_editing"
    route = AuthoringContextRoute(
        title="Inspect or edit typed UI state",
        use_when=(
            "one exact UI-backed field, inheritance value, snapshot, or branch "
            "must be inspected or changed"
        ),
    )



class CatalogPreparationReadinessSection(
    AuthoringContextSection,
    FirstUseWorkflowContext,
    PipelineAuthoringRulesContext,
    CustomFunctionAuthoringRulesContext,
):
    """One readiness entrypoint shared by first-use and pipeline contexts."""

    section_id = "catalog_preparation_readiness"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        return f"""=== COLD LOCAL CATALOGUE READINESS ===
Before first cold {agent_capabilities.search_functions.name}, discover "catalog preparation"
with {agent_capabilities.search_capabilities.name}. If no endpoint exists, explicitly call
{agent_capabilities.start_owned_runtime.name} with the intended local port; admit its native
launch destinations and retain the exact child handle. Observe
{agent_capabilities.observe_owned_runtime.name} until ready; never adopt a foreign endpoint or
replay uncertain startup. Then call {agent_capabilities.start_function_catalog_preparation.name}
on the intended existing endpoint and observe that exact handle until READY. Keep cold warming
separate from 10-second tool observations; a timeout does not authorise restart/replay or
mutation. Close your retained child with {agent_capabilities.close_owned_runtime.name}; require
exact process exit, not lost listeners. If not exposed, report the surface boundary rather than
guess a route."""


class PipelineSystemModelSection(
    AuthoringContextSection,
    PipelineSystemModelContext,
):
    section_id = "pipeline_system_model"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        return f"""=== EXECUTION MENTAL MODEL ===
- The public declaration is PipelineConfig plus an ordered list[FunctionStep]. FunctionStep.func accepts a callable, (callable, kwargs), a list chain, or a dictionary keyed by compiled group identity; nested lazy configs own processing, sources, materialization, data types, filters, and sinks.
- Five independent questions govern each step: variable_components says what varies along the assembled array axis; group_by partitions the assembled value and routes only dictionary patterns; input_source chooses previous-step or pipeline-start main flow; callable ArtifactSpec declarations name semantic inputs and outputs; compiled materialization plans decide what persists. ProcessingContract separately declares per-slice, whole-stack, flexible, or volumetric-to-slice callable semantics.
- A separately named source is not a third InputSource value: it is a declared artifact input satisfied by step source bindings or a prior producer. Runtime-store availability lets downstream steps consume a typed runtime value, table, or external resource, but does not itself promise a persistent file.
- Configuration has two independent inheritance axes. Scope precedence is global -> pipeline -> step, where a lazy raw None means inherit. Nominal specialization says which related policies share a default: for example, pipeline partition filters constrain the execution domain, step specializations inherit that scope unless overridden, and output/checkpoint filters narrow their own emission or persistence.
- Workload filters and output filters are not interchangeable. `pipeline_config.partition_filter_config` is applied before per-partition contexts compile, so it reduces loading, memory, and processing. A sink-local filter only suppresses emission after processing; a materialization/path filter only suppresses persistent output.
- ObjectState resolves those scope and nominal relationships once. Compilation validates sources, function patterns, artifacts, memory, scope, and workers, then emits a CompiledExecutionBundle. Workers consume that typed bundle and record typed runtime values; they do not reconstruct contracts from strings or sidecars.
- If this model is unclear, call {agent_capabilities.explain_architecture.name} for only the relevant pipeline, source, or runtime topic, or retrieve one targeted knowledge document when available."""


class RuntimeUiCoordinationSection(
    AuthoringContextSection,
    RuntimeUiCoordinationContext,
):
    section_id = "runtime_ui_coordination"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        app = Application.active()
        code_document_id = DatasetListCodeDocumentIdentity.require_value()
        state_surface_id = DatasetListStateSurfaceIdentity.require_value()
        document_fields = ", ".join(DatasetManagerDocumentAssignments.names())
        workflow_names = ", ".join(
            operation.operation_id
            for operation in SessionOperation.all()
            if issubclass(operation, DatasetWorkflowOperation)
        )
        return f"""=== RUNTIME AND UI COORDINATION ===
- If the {app.display_name} UI is open and the user should see the work, use the UI bridge path: read/apply {code_document_id} as one complete document ({document_fields}), then dispatch {workflow_names} through {agent_capabilities.ui_selected_dataset_workflow.name}.
- The headless session (the {app.name}_session_* and dataset tools) is a session with no renderer: it can execute and write output datasets, but its rows, ObjectState snapshots, and selection belong to the MCP process, not to an open UI; use the UI path when the user should see the work.
- A UI bridge mutation receipt and a workflow terminal state are separate evidence. Retain the returned operation_id, wait once with {agent_capabilities.ui_wait_for_operation_receipt.name} only for bridge receipt terminality, then wait with {agent_capabilities.ui_session_events.name}(after_sequence=<the action's event_sequence>) and read {state_surface_id} with {agent_capabilities.ui_get_state_surface.name} when events arrive, until the selected dataset's compile/run state is terminal; do not poll on a timer.
- An observation timeout does not mean the job failed or stopped. Keep the operation and execution identities, inspect bridge health, then resume reading the same receipt or workflow state. If a mutation response was lost, reconcile current state before retrying; do not issue another Run to test whether the first one started.
- After UI-owned runs, confirm source and output rows on that state surface, then inspect/query the output dataset from those visible paths."""


class StateCodeRoundtripSection(
    AuthoringContextSection,
    StateCodeRoundtripContext,
):
    section_id = "state_code_roundtrip"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        return f"""=== OBJECTSTATE AND CODE ROUNDTRIP ===
- ObjectState is the edit/provenance layer for config, pipelines, steps, and code surfaces. When code-document capabilities are exposed, read the current document before assuming UI text or raw None values. When capability discovery exposes the advanced field tools, {agent_capabilities.ui_list_object_state_scopes.name} and {agent_capabilities.ui_get_object_state_fields.name} provide finer inspection. Code-document editing can work without those advanced tools, but only when its own capabilities are exposed; if neither route is available, report the capability-profile boundary before attempting a UI edit.
- Field markers are semantic: * means unsaved/dirty, _ means differs from defaults, inherited/resolved values show lazy/default resolution even when raw values are None.
- Code documents are live typed bidirectional UI<->code projections over ObjectState-backed UI objects, not freeform files. Read, validate, and apply them through their declared capabilities with fresh revision tokens.
- UI mutations can create snapshots and branches. Inspect them with {agent_capabilities.ui_list_snapshots.name} and {agent_capabilities.ui_list_branches.name}; recover an approved prior state with {agent_capabilities.ui_restore_snapshot.name}, return from historical inspection with {agent_capabilities.ui_time_travel_head.name}, and change branches only through {agent_capabilities.ui_switch_branch.name}.
- A code export preserves current declarations; a snapshot catalogue lists recovery points. Neither exports the full restorable history. For a state-preserving restart, discover the running UI's {RestartApplication.operation_id!r} action through {agent_capabilities.ui_list_actions.name}, honour its availability and confirmation policy, then rediscover the new bridge and verify restored state. An older running UI may not expose that action: retain it and report the boundary instead of killing it or claiming a code export preserves its history."""


class ConfigSchemaHintsSection(AuthoringContextSection, PipelineAuthoringRulesContext):
    section_id = "config_schema_hints"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        schemas = (
            service.config_service.describe_schema("global"),
            service.config_service.describe_schema("pipeline"),
        )
        lines = [
            "=== CONFIG SCHEMA HINTS ===",
            (
                f"Use {agent_capabilities.describe_config_schema.name} for the "
                "top-level family map, then pass one returned path_prefix for its "
                "reflected nested schema before editing fields."
            ),
        ]
        for schema in schemas:
            lines.extend(cls._schema_lines(schema, service.max_config_fields))
        return "\n".join(lines)

    @classmethod
    def _schema_lines(cls, schema: ConfigSchema, max_config_fields: int) -> list[str]:
        visible_fields = tuple(field for field in schema.fields if not field.ui_hidden)
        lines = [f"\n## {schema.config_type}"]
        for field in visible_fields[:max_config_fields]:
            traits = (
                "required" if field.required else "optional",
                *(("lazy",) if field.lazy else ()),
            )
            lines.append(f"- {field.path}: {field.type_repr} ({', '.join(traits)})")
        if len(visible_fields) > max_config_fields:
            remaining = len(visible_fields) - max_config_fields
            lines.append(f"- ... {remaining} more fields")
        return lines


class CustomFunctionRulesSection(
    AuthoringContextSection,
    CustomFunctionAuthoringRulesContext,
):
    section_id = "custom_function_rules"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        app = Application.active()
        return f"""=== CUSTOM FUNCTION RULES ===
- Decorate exactly one callable with a memory decorator such as @numpy.
- The first array argument is supplied by {app.display_name} at runtime; do not pass it as a FunctionStep kwarg.
- Prefer concrete typed parameters with serializable defaults.
- Preserve dtype unless intentionally changing representation.
- Declare non-main-flow outputs with typed ArtifactSpec declarations instead of writing ad hoc sidecar files.
- Do not close over GUI, filesystem, or live process state."""


class CustomFunctionTemplateSection(
    StaticAuthoringContextSection,
    CustomFunctionAuthoringRulesContext,
):
    section_id = "custom_function_template"
    content = '''=== MINIMAL NUMPY CUSTOM FUNCTION ===
```python
from arraypipe.memory import numpy
import numpy as np

@numpy
def robust_clip(array_input, low_percentile: float = 1.0, high_percentile: float = 99.0):
    """Clip values to robust percentiles while preserving dtype."""
    array = np.asarray(array_input)
    if array.size == 0:
        return array_input
    low = np.percentile(array, low_percentile)
    high = np.percentile(array, high_percentile)
    if high <= low:
        return array_input
    return np.clip(array, low, high).astype(array.dtype, copy=False)
```'''


class CustomFunctionRegistrationSection(
    AuthoringContextSection,
    CustomFunctionAuthoringRulesContext,
):
    section_id = "custom_function_registration"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        return f"""=== REGISTRATION WORKFLOW ===
- Register reviewed source through {agent_capabilities.register_custom_function.name}; that capability delegates to the nominal CustomFunctionManager and owns persistence and registry refresh.
- Search with {agent_capabilities.search_functions.name}, describe the returned function_id with {agent_capabilities.describe_function.name}, then request the pipeline context to add the function and validate its compiled artifact plan."""


class FirstUseOrientationSection(
    AuthoringContextSection,
    FirstUseWorkflowContext,
):
    section_id = "first_use_orientation"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        app = Application.active()
        profile = AgentProfile.active()
        route_lines = []
        for declaration in AuthoringContextDeclaration.registered():
            if (
                declaration is cls
                or declaration.require_kind() == FirstUseAuthoringContext.kind
            ):
                continue
            route = declaration.require_route()
            route_lines.append(
                f'- kind="{declaration.require_kind()}" — {route.title}: {route.use_when}.'
            )
        routes = "\n".join(route_lines)
        return f"""=== CORE MODEL IN ONE PASS ===
- {app.display_name} is a typed compiler/runtime for {profile.workflow_subject} built on ArrayPipe. It projects dataset sources into a storage-independent virtual workspace, compiles PipelineConfig plus ordered FunctionStep declarations, resolves multidimensional grouping and artifact contracts, and executes through typed runtime values.
- Choose the state owner before choosing file formats or tools. If the user asks to open, show, continue, or edit work in the desktop, the UI-owned route always takes precedence over a headless session.

=== CHOOSE ONE TASK ROUTE ===
Request exactly one matching context with {agent_capabilities.get_authoring_context.name}; deepen into another only when the workflow reaches that boundary. Reuse this router after a handoff or a change of task; first_use is not a one-time setup step.
{routes}

=== SAFE FIRST ACTION ===
- Start read-only. Query the active surface through {agent_capabilities.search_capabilities.name} with task-relevant workflow, target, or text filters; its registry-owned metadata is the authority for what this server exposes. Use {agent_capabilities.list_capabilities.name} only when the complete selected surface is required.
- Guides describe workflows across capability profiles. Confirm a named tool is exposed before calling it. Desktop actions are discovered separately through {agent_capabilities.ui_list_actions.name}; an empty capability search does not establish that a running window lacks the action.
- Before operating a live desktop workflow, call {agent_capabilities.ui_list_windows.name} and resolve visible modal top-level windows first. Inspect each dialog through {agent_capabilities.ui_get_widget_tree.name} and invoke its declared button through {agent_capabilities.ui_invoke_widget_action.name}; acknowledge completed operations, cancel unsolicited update/restart prompts, and never use desktop-coordinate automation.
- Request the matching task context before mutation. Do not read every knowledge document, enumerate every function, or invent config fields up front.
- If returned guidance is truncated, retrieve the same context with a sufficient max_chars before acting on an incomplete workflow."""


class HeadlessExecutionStepsSection(
    AuthoringContextSection,
    HeadlessExecutionContext,
):
    section_id = "headless_execution_steps"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        return f"""=== HEADLESS EXECUTION WORKFLOW ===
- Add the dataset with {agent_capabilities.add_datasets.name} (it returns the dataset scope ids), then give it reviewed Python source with {agent_capabilities.set_dataset_pipeline.name} (render a draft with {agent_capabilities.render_pipeline_source.name}). The source requires pipeline_steps and accepts an omitted pipeline_config as PipelineConfig(); never send config through a parallel side channel.
- Inspect first with {agent_capabilities.inspect_pipeline_source_artifact_plan.name}: it returns compiled source-workspace, step, group, artifact-output, and persistent-materialization plans, but not values that only exist during execution. Initialize with {agent_capabilities.initialize_datasets.name}, then compile with {agent_capabilities.compile_datasets.name} after those plans are sound.
- Run with {agent_capabilities.run_datasets.name}. Every operation returns the event_sequence it started at: wait with {agent_capabilities.session_events.name}(after_sequence=...) and read {agent_capabilities.session_datasets.name} when an event arrives, instead of polling. Then inspect/query output datasets before claiming success.
- To stop a running batch, use {agent_capabilities.stop_execution.name}; the datasets' terminal status arrives as session events. Do not infer cancellation from a client timeout.
- A normal completed-job status is lifecycle evidence, not a dump of RuntimeValueStore. Request kind="debugging" when an intermediate invocation value or artifact must be inspected.
- Headless sessions do not update Dataset Manager selection, snapshots, or output auto-add. Use the UI-visible workflow when those are required."""


class DebuggingWorkflowSection(
    AuthoringContextSection,
    DebuggingWorkflowContext,
):
    section_id = "debugging_workflow"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        debug_surface_id = (
            PipelineDebugSessionStateSurfaceIdentityDeclaration.require_value()
        )
        return f"""=== DEBUGGING WORKFLOW ===
- Diagnose the first failing boundary. A declaration/config problem, compiled-plan problem, paused runtime-value problem, and persisted-output problem require different evidence; do not reconstruct one from another's filenames or logs.
- Before execution, call {agent_capabilities.inspect_pipeline_source_artifact_plan.name}. Inspect the exact source workspace, step/group identities, typed artifact inputs/outputs, and materialization paths. This is compiled intent, not proof that a runtime value was produced.
- In the desktop route, select the dataset row and compile it, then read {debug_surface_id} with {agent_capabilities.ui_get_state_surface.name}. List {agent_capabilities.ui_list_actions.name} for its debug toolbar and invoke the declared Debug, Step, Run to Pause, Restart, Stop, or Inspect Runtime action only when its typed enabled state permits it.
- The debug-session surface owns phase, session/execution identity, source group, cursor, current/last frame, snapshot-store identity, and exact disabled reasons. Wait for an operation receipt with {agent_capabilities.ui_wait_for_operation_receipt.name}, then re-read the surface; do not repeatedly invoke an action while it is pending.
- Read the paused worker directly with {agent_capabilities.inspect_debug_runtime_values.name}, passing the active debug_session_id and its runtime-server connection. Follow returned typed references to inspect bounded row or array content at its owner.
- A debug snapshot makes replay/inspection possible; it is not user-facing persistence. Use step materialization for an ordinary main-flow checkpoint or artifact materialization for a named typed output."""


class ObjectStateEditingStepsSection(
    AuthoringContextSection,
    ObjectStateEditingContext,
):
    section_id = "objectstate_editing_steps"

    @classmethod
    def render(cls, service: AgentAuthoringContextService) -> str:
        del service
        return f"""=== OBJECTSTATE EDITING WORKFLOW ===
- Discover these advanced field tools on the current capability profile first. If they are not exposed, check whether code-document capabilities are exposed. When available, request kind="{UiVisibleWorkflowAuthoringContext.require_kind()}" and use its revision-checked code documents. If neither route is available, report the capability-profile boundary before attempting a UI edit; do not assume a tool named in a guide is available on every server.
- List scopes and fields with {agent_capabilities.ui_list_object_state_scopes.name} and {agent_capabilities.ui_get_object_state_fields.name}; use {agent_capabilities.ui_describe_object_state_field.name} when a field's semantics are unclear.
- Apply field changes with {agent_capabilities.ui_mutate_object_state_field.name}; keep save/commit explicit through managed UI actions so dirty/default markers remain inspectable.
- A field-mutation request token is idempotency, not a base-revision guard. Confirm branch head, re-read the exact field immediately before one small approved mutation, and verify the field and related state surface immediately afterward; prefer a revision-checked code document for related atomic changes.
- List recovery state with {agent_capabilities.ui_list_snapshots.name} and {agent_capabilities.ui_list_branches.name}. Use {agent_capabilities.ui_restore_snapshot.name} for an approved exact rollback, {agent_capabilities.ui_time_travel_head.name} to return to the current branch head, and {agent_capabilities.ui_switch_branch.name} only for an intentional branch change. Re-read the affected field and state surface after every recovery mutation."""
