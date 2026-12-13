"""Domainless authoring-context facets and default routes for ArrayPipe agents."""

from __future__ import annotations

from arraypipe.agent.authoring_context_declarations import (
    AuthoringContextDeclaration,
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
