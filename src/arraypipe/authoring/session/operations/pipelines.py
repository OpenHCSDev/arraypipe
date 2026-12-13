"""Operations on the current dataset's pipeline."""

from __future__ import annotations

from formbridge.contracts import AgentError
from arraypipe.agent.dto.session import (
    DatasetRequest,
    PipelineFileRequest,
    PipelineStepTargetsRequest,
    SessionOperationResult,
)
from arraypipe.authoring.session.operations import (
    EditRendererOperation,
    HeadlessOperation,
    RendererOperation,
    SessionOperation,
    ShowCodeOperation,
)


class InitializedDatasetOperation(SessionOperation):
    """Needs the request's dataset to be initialized."""

    selection_mode = "current"

    def available(self, request) -> AgentError | None:
        error = super().available(request)
        if error is not None:
            return error
        if not request.scope_id:
            return AgentError(
                code="dataset_selection_required",
                message=f"{self.label} needs a current dataset.",
            )
        if not self.session.is_initialized(request.scope_id):
            return AgentError(
                code="dataset_not_initialized",
                message=f"{self.label} needs an initialized dataset.",
            )
        return None


class EditablePipelineOperation(InitializedDatasetOperation):
    """Also needs the dataset's definition not to be in preparation."""

    def available(self, request) -> AgentError | None:
        error = super().available(request)
        if error is not None:
            return error
        if self.session.has_pending_definition_work(request.scope_id):
            return AgentError(
                code="dataset_definition_pending",
                message="The dataset is initializing or compiling.",
            )
        return None


class CurrentDatasetRequestMixin(SessionOperation):
    request = DatasetRequest

    def selection_request_args(self, scope_ids):
        del scope_ids
        return (self.session.current_scope_id,)


class SelectedStepsOperation(EditablePipelineOperation):
    request = PipelineStepTargetsRequest
    selection_mode = "selected"

    def selection_request_args(self, scope_ids):
        return (self.session.current_scope_id, tuple(scope_ids))

    def available(self, request) -> AgentError | None:
        error = super().available(request)
        if error is not None:
            return error
        if not request.step_scope_ids:
            return AgentError(
                code="step_selection_required",
                message=f"{self.label} needs selected steps.",
            )
        return None


class AddPipelineStep(CurrentDatasetRequestMixin, EditablePipelineOperation, RendererOperation):
    operation_id = "add_step"
    label = "Add"
    tooltip = "Add new pipeline step"
    description = "Opens the step editor for a new step."
    side_effects = ("opens_step_editor", "may_mutate_pipeline")
    confirmation_required = True


class DeletePipelineSteps(SelectedStepsOperation, HeadlessOperation):
    operation_id = "delete_steps"
    label = "Del"
    tooltip = "Delete selected steps"
    description = "Deletes steps from one dataset's pipeline."
    side_effects = ("mutates_pipeline",)

    def run(self, request) -> SessionOperationResult:
        self.session.delete_steps(request.scope_id, request.step_scope_ids)
        return self.completed(request.step_scope_ids)


class EditPipelineStep(SelectedStepsOperation, EditRendererOperation):
    operation_id = "edit_step"
    tooltip = "Edit selected step"
    description = "Opens the step editor for the selected step."
    side_effects = ("opens_step_editor", "may_mutate_step")


class LoadExamplePipeline(
    CurrentDatasetRequestMixin, EditablePipelineOperation, HeadlessOperation
):
    operation_id = "load_example_pipeline"
    label = "Auto"
    tooltip = "Load the example pipeline (basic_pipeline.py)"
    description = "Replaces the dataset's pipeline with the application's example pipeline."
    side_effects = ("mutates_pipeline",)

    def run(self, request) -> SessionOperationResult:
        self.session.load_example_pipeline(request.scope_id)
        return self.completed((request.scope_id,))


class LoadPipelineFile(HeadlessOperation):
    operation_id = "load_pipeline_file"
    label = "Load pipeline"
    tooltip = "Load the dataset's pipeline from a file"
    description = (
        "Replaces one dataset's pipeline with a pipeline file in any registered "
        "format (.py pipeline documents or registered domain importer formats)."
    )
    request = PipelineFileRequest
    side_effects = ("mutates_pipeline",)

    def available(self, request) -> AgentError | None:
        if request.scope_id not in self.session.dataset_scope_ids():
            return AgentError(
                code="unknown_dataset",
                message=f"Unknown dataset scope id: {request.scope_id}.",
            )
        return None

    def run(self, request) -> SessionOperationResult:
        self.session.load_pipeline_file(request.scope_id, request.path)
        return self.completed((request.scope_id,))


class ShowPipelineCode(
    CurrentDatasetRequestMixin, InitializedDatasetOperation, ShowCodeOperation
):
    operation_id = "show_pipeline_code"
    tooltip = "Edit pipeline as Python code"
    description = "Opens the pipeline code document."
