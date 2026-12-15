"""Compile-time payload-axis requirement validation for pipeline compilation sessions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from arraypipe.callable.callable_request_binding import PayloadAxisRequirement
from arraypipe.array_callable.compiled_function_group import CompiledFunctionGroup
from arraypipe.array_pipeline.compiled_step_plan import CompiledStepPlan
from arraypipe.payload.image_file_serialization import require_image_file_source_metadata
from arraypipe.array_pipeline.compilation_session import CompilationSession
from arraypipe.dataset_sources.source_binding_plans import CompiledSourceBindingPlan
from arraypipe.dataset_sources.source_binding_roles import PrimaryPlaneRole


@dataclass(frozen=True, slots=True)
class PayloadAxisRequirementValidator:
    """Prove callable-declared payload-axis requirements for one compilation session."""

    session: CompilationSession

    def validate(self) -> None:
        """Prove every callable-declared payload-axis requirement before execution."""
        failures: list[str] = []
        for step_index, plan in self.session.plans.items():
            pattern = plan.compiled_function_pattern
            if pattern is None:
                continue
            for group in pattern.groups:
                for invocation_index, invocation in enumerate(group.invocations):
                    requirement = invocation.contract.payload_axis_requirement
                    if requirement is None:
                        continue
                    owner = (
                        f"step {step_index} ({plan.step_name!r}), group "
                        f"{group.group_key!r}, invocation "
                        f"{invocation.contract.function_name!r}"
                    )
                    prefix_proof = group.payload_axis_proof(
                        requirement,
                        stop_before=invocation_index,
                    )
                    prefix_proof.validate_obligation(
                        failure_message=lambda unproved: (
                            f"{owner}: requirement {requirement.label} "
                            "is not preserved by earlier callable "
                            f"{unproved.contract.function_name!r} in the "
                            "same group."
                        ),
                        source_validation=lambda: self._validate_inherited_requirement(
                            plan=plan,
                            group=group,
                            grouped_pattern=pattern.is_grouped,
                            owner=owner,
                            requirement=requirement,
                            failures=failures,
                        ),
                        failures=failures,
                    )
        if failures:
            raise ValueError(
                "Payload axis requirements failed before execution:\n- "
                + "\n- ".join(failures)
            )

    def _validate_source_anchor(
        self,
        plan: CompiledStepPlan,
        group: CompiledFunctionGroup,
        *,
        owner: str,
        grouped_pattern: bool,
        requirement: PayloadAxisRequirement,
        failures: list[str],
    ) -> bool:
        """Validate an exact source anchor, or leave ancestry work outstanding."""
        declared_plan = plan.source_binding_plan
        if grouped_pattern and not plan.execution_group_scope.as_grouped():
            raise ValueError(
                f"{owner}: cannot project source bindings for a grouped callable "
                "pattern without a routed component scope."
            )
        execution_scope = plan.execution_group_scope
        source_binding_plan = CompiledSourceBindingPlan()
        component_value = None
        try:
            if not declared_plan.has_primary_content:
                component_value = None
            elif not grouped_pattern:
                component_value = execution_scope.single_key()
            else:
                component_value = execution_scope.resolve_runtime_key(group.group_key)
            if declared_plan.has_primary_content:
                main_flow_refs = group.main_flow_input_refs_for_component(
                    execution_scope,
                    component_value,
                    source_bindings=declared_plan,
                )
                source_binding_plan = (
                    declared_plan.for_artifact_refs(main_flow_refs)
                    if main_flow_refs is not None
                    else declared_plan.for_main_flow_scope(
                        component=execution_scope.component,
                        group_key=component_value,
                    )
                )
        except ValueError as error:
            routed_group = group.group_key if grouped_pattern else component_value
            raise ValueError(
                f"{owner}: cannot project source bindings for routed group "
                f"{routed_group!r} on "
                f"{execution_scope.component_label!r}: {error}"
            ) from error
        if source_binding_plan.primary_plane_bindings:
            self._validate_pipeline_start_requirement(
                source_binding_plan=source_binding_plan,
                owner=owner,
                requirement=requirement,
                failures=failures,
            )
            return True
        if plan.requires_terminal_source_projection:
            raise ValueError(
                f"{owner}: no exact primary source-binding projection represents "
                f"this callable's main flow at step {plan.step_index}."
            )
        return False

    def _validate_inherited_requirement(
        self,
        *,
        plan: CompiledStepPlan,
        group: CompiledFunctionGroup,
        grouped_pattern: bool,
        owner: str,
        requirement: PayloadAxisRequirement,
        failures: list[str],
    ) -> bool:
        """Validate inheritance until a declaration creates the required payload axis."""
        if self._validate_source_anchor(
            plan,
            group,
            owner=owner,
            grouped_pattern=grouped_pattern,
            requirement=requirement,
            failures=failures,
        ):
            return True
        try:
            ancestry = self.session.main_flow_plan_ancestry(plan.step_index)
        except ValueError as error:
            failures.append(
                f"{owner}: requirement {requirement.label} has an "
                f"invalid compiled step dependency: {error}"
            )
            return True

        for producer in ancestry[1:]:
            producer_pattern = producer.compiled_function_pattern
            if not producer.has_compiled_function_pattern or producer_pattern is None:
                failures.append(
                    f"{owner}: requirement {requirement.label} has no "
                    f"compiled producer proof for step {producer.step_index}."
                )
                return True
            try:
                producer_group = producer_pattern.group_for_component(group.group_key)
            except ValueError as error:
                failures.append(
                    f"{owner}: requirement {requirement.label} cannot "
                    f"select a producing group from step "
                    f"{producer.step_index}: {error}"
                )
                return True
            if producer_group is None:
                failures.append(
                    f"{owner}: requirement {requirement.label} has no "
                    f"producer group {group.group_key!r} at step {producer.step_index}."
                )
                return True
            if not producer_group.invocations:
                failures.append(
                    f"{owner}: requirement {requirement.label} has an "
                    f"empty producer group at step {producer.step_index}."
                )
                return True
            proof = producer_group.payload_axis_proof(requirement)
            if proof.validate_obligation(
                failure_message=lambda unproved: (
                    f"{owner}: requirement {requirement.label} is not "
                    f"preserved by producer step {producer.step_index} callable "
                    f"{unproved.contract.function_name!r}."
                ),
                source_validation=lambda: self._validate_source_anchor(
                    producer,
                    producer_group,
                    owner=owner,
                    grouped_pattern=producer_pattern.is_grouped,
                    requirement=requirement,
                    failures=failures,
                ),
                failures=failures,
            ):
                return True

        current = ancestry[-1]
        try:
            current.main_input_dependency.require_pipeline_start()
        except ValueError as error:
            failures.append(
                f"{owner}: requirement {requirement.label} cannot be "
                f"traced to an exact pipeline-start source: {error}"
            )
            return True
        self._validate_pipeline_start_requirement(
            source_binding_plan=CompiledSourceBindingPlan(),
            owner=owner,
            requirement=requirement,
            failures=failures,
        )
        return True

    def _validate_pipeline_start_requirement(
        self,
        *,
        source_binding_plan: CompiledSourceBindingPlan,
        owner: str,
        requirement: PayloadAxisRequirement,
        failures: list[str],
    ) -> None:
        """Validate every exact selected source for one pipeline-start callable."""
        workspace_projection = self.session.source_workspace_projection
        declared_bindings = source_binding_plan.primary_plane_bindings
        if declared_bindings:
            selected = tuple(
                (source_projection, binding.load_as_monochrome, binding.alias)
                for binding in declared_bindings
                for source_projection in (
                    projection
                    for projection in (
                        workspace_projection.source_projections_by_virtual_path.values()
                    )
                    if projection.matches_binding(binding)
                )
            )
            matched_aliases = frozenset(alias for _, _, alias in selected)
            for binding in declared_bindings:
                if binding.alias not in matched_aliases:
                    failures.append(
                        f"{owner}: no exact source projection proves binding "
                        f"{binding.alias!r} for requirement "
                        f"{requirement.label}."
                    )
        else:
            selected = tuple(
                (projection, False, "<pipeline-start>")
                for projection in (
                    workspace_projection.source_projections_by_virtual_path.values()
                )
                if projection.projection_role is PrimaryPlaneRole
            )
        if not selected:
            failures.append(
                f"{owner}: no exact selected source proves requirement "
                f"{requirement.label}."
            )
            return

        filemanager = self.session.context.filemanager
        workspace_root = workspace_projection.workspace_root
        if filemanager is None or workspace_root is None:
            failures.append(
                f"{owner}: exact physical source headers cannot be resolved "
                "without a file manager and virtual-workspace root."
            )
            return

        for source_projection, load_as_monochrome, binding_alias in selected:
            source_ref = source_projection.ref
            try:
                physical_source = filemanager.physical_source_path(
                    source_ref.backend_address,
                    source_ref.backend,
                    base_path=workspace_root,
                )
                if physical_source is None:
                    raise ValueError(
                        "storage backend does not expose a physical source path"
                    )
                source_path = Path(physical_source)
                metadata = require_image_file_source_metadata(source_path)
                requirement.validate_source_metadata(
                    metadata,
                    source_path=source_path,
                    load_as_monochrome=load_as_monochrome,
                )
            except (OSError, ValueError) as error:
                failures.append(
                    f"{owner}: binding {binding_alias!r}, source "
                    f"{source_ref.backend_address!r} does not prove "
                    f"{requirement.label}: {error}"
                )
