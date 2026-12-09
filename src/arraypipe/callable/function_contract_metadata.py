"""Dependency-free callable contract metadata keys."""

from __future__ import annotations

from typing import ClassVar


class FunctionContractAttribute:
    """Callable namespace keys owned by function-level contract decorators."""

    artifact_inputs: ClassVar[str] = "__artifact_inputs__"
    artifact_outputs: ClassVar[str] = "__artifact_outputs__"
    processing_contract: ClassVar[str] = "__processing_contract__"
    execution_scope: ClassVar[str] = "__arraypipe_execution_scope__"
    completion_reuse: ClassVar[str] = "__arraypipe_completion_reuse__"
    raw_processing_function: ClassVar[str] = "__arraypipe_raw_processing_function__"
    canonical_signature: ClassVar[str] = "__arraypipe_canonical_signature__"
    raw_runtime_signature: ClassVar[str] = "__arraypipe_raw_runtime_signature__"
    processing_prepare: ClassVar[str] = "__arraypipe_prepare__"
    runtime_adapter: ClassVar[str] = "__runtime_adapter__"
    runtime_image_execution_mode: ClassVar[str] = (
        "__arraypipe_runtime_image_execution_mode__"
    )
    callable_request_binding: ClassVar[str] = "__arraypipe_callable_request_binding__"
    artifact_input_parameter_names: ClassVar[str] = (
        "__arraypipe_artifact_input_parameter_names__"
    )
    repeated_return_slots: ClassVar[str] = "__arraypipe_repeated_return_slots__"
    runtime_bound_parameters: ClassVar[str] = "__arraypipe_runtime_bound_parameters__"
    runtime_context_parameter: ClassVar[str] = "__arraypipe_runtime_context_parameter__"
    required_axis_roles: ClassVar[str] = "__arraypipe_required_axis_roles__"
    variable_component_stack_requirement: ClassVar[str] = (
        "__arraypipe_variable_component_stack_requirement__"
    )
    allowed_group_by_roles: ClassVar[str] = "__arraypipe_allowed_group_by_roles__"
    object_label_input_execution_mode: ClassVar[str] = (
        "__object_label_input_execution_mode__"
    )
    image_payload_consumption: ClassVar[str] = "__arraypipe_image_payload_consumption__"
    payload_axis_requirement: ClassVar[str] = "__arraypipe_payload_axis_requirement__"
    payload_axis_transition: ClassVar[str] = "__arraypipe_payload_axis_transition__"
    declaration_revision: ClassVar[str] = "__arraypipe_declaration_revision__"

    declaration_validation: ClassVar[str] = "__arraypipe_declaration_validation__"
