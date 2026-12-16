"""FuncStep memory and axis contract validation."""

from __future__ import annotations

import importlib
import logging
import re
from typing import Any, Callable, List, Sequence, Tuple, get_type_hints

from arraypipe.application import Application
from arraypipe.array_pipeline.component_validation import ValidationResult
from arraypipe.array_pipeline.step_dependencies import NoMainFlowInput
from arraypipe.array_steps.function_step import FunctionStep
from arraypipe.artifact_store.runtime_artifact_batch import RuntimeArtifactBatch
from arraypipe.axes.axis_declarations import Axis, AxisFamily, Ungrouped
from arraypipe.callable.callable_declarations import FunctionStepExecutionScope
from arraypipe.callable.variable_component_stack_requirement import (
    VariableComponentStackRequirementRequest,
)
import ast
import os
import sys
from functools import lru_cache
from typing import Optional, Set

logger = logging.getLogger(__name__)



class ImportStatementExtractor(ast.NodeVisitor):
    """
    AST visitor to extract import statements from a function's source code.

    This visitor identifies explicit import statements (import x, from x import y)
    both at the module level and inside functions. It does not analyze attribute
    access patterns, avoiding false positives from local aliases like 'np' instead
    of 'numpy'.
    """

    def __init__(self, module_name: Optional[str] = None):
        """
        Initialize the extractor.

        Args:
            module_name: The name of the module being analyzed (for resolving relative imports)
        """
        self.modules: Set[str] = set()
        self.module_name = module_name
        excluded: set[str] = (
            set(sys.stdlib_module_names)
            | {
                "typing_extensions",
                "builtins",
                "__builtins__",
                "__future__",
                "arraypipe",
            }
        )
        if module_name:
            excluded.add(module_name.split(".")[0])
        self.stdlib_modules = excluded

    def visit_Import(self, node: ast.Import) -> None:
        """Visit import statements."""
        for alias in node.names:
            module_name = alias.name.split(".")[0]
            self._add_module_if_external(module_name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Visit function definitions to extract inline imports."""
        self.visit_function_scope(node)

    def visit_function_scope(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> None:
        """Visit any function-like scope while preserving inline import discovery."""
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Visit from-import statements (AST uses node.level for relative imports)."""
        level = node.level or 0

        if level > 0:
            # Relative import: use node.level to determine how many levels to go up
            absolute_module = self._resolve_relative_import(node.module, level)
            if absolute_module:
                # Only consider the true top-level package
                self._add_module_if_external(absolute_module.split(".")[0])
        elif node.module:
            # Absolute import: no level means it's an absolute import
            self._add_module_if_external(node.module.split(".")[0])

        self.generic_visit(node)

    def _resolve_relative_import(
        self, module: Optional[str], level: int
    ) -> Optional[str]:
        """Resolve an ImportFrom module and level to an absolute module name.

        Args:
            module: The ImportFrom module (e.g. 'image_stack_operations' for
                `from .image_stack_operations import ...`).
            level: The ImportFrom level (1='.', 2='..', ...).

        Returns:
            Absolute module name if resolution succeeds, None otherwise
        """
        if self.module_name is None:
            return None

        # Split the current module name into parts
        # e.g., 'mypkg.processing.backends.processors.numpy_processor'
        # -> ['mypkg', 'processing', 'backends', 'processors', 'numpy_processor']
        module_parts = self.module_name.split(".")

        # Remove the last part (the module name itself)
        # e.g., ['mypkg', 'processing', 'backends', 'processors', 'numpy_processor']
        # -> ['mypkg', 'processing', 'backends', 'processors']
        module_parts = module_parts[:-1]

        # Go up the specified number of levels
        # In Python relative imports:
        # - '.' (level=1) means current package (same directory) -> don't go up
        # - '..' (level=2) means parent package -> go up 1 level
        # - '...' (level=3) means grandparent package -> go up 2 levels
        # So we need to go up (level - 1) levels
        levels_to_go_up = max(level - 1, 0)

        if levels_to_go_up >= len(module_parts):
            return None

        module_parts = (
            module_parts[:-levels_to_go_up] if levels_to_go_up > 0 else module_parts
        )

        # Add the module path parts (may be nested like "utils.foo")
        if module:
            modules = module.split(".")
            module_parts.extend(modules)

        # Join to get the absolute module name
        absolute_module = ".".join(module_parts)
        return absolute_module

    def _add_module_if_external(self, module_name: str) -> None:
        """
        Add a module if it's external (not stdlib, builtin, arraypipe, or the owner package).

        Args:
            module_name: The module name to check
        """
        if module_name in self.stdlib_modules:
            return
        self.modules.add(module_name)

def extract_import_statements(func: Callable) -> Set[str]:
    """
    Extract explicit import statements from a function's module's source code.

    This function parses the entire module's source code using AST and identifies
    only explicit import statements (import x, from x import y), avoiding
    false positives from attribute access patterns.

    Args:
        func: The function to analyze for import statements

    Returns:
        Set of top-level module names that are explicitly imported
    """
    # Get the module name from the function
    module_name = func.__module__
    if module_name is None:
        return set()

    try:
        module = importlib.import_module(module_name)
        module_file = module.__file__
        if module_file is None:
            return set()
        stat = os.stat(module_file)
    except (ImportError, OSError, ValueError):
        # Can't get source code
        return set()

    return set(
        _extract_import_statements_from_module_file(
            module_name,
            module_file,
            stat.st_mtime_ns,
            stat.st_size,
        )
    )

@lru_cache(maxsize=512)
def _extract_import_statements_from_module_file(
    module_name: str,
    module_file: str,
    mtime_ns: int,
    size_bytes: int,
) -> frozenset[str]:
    del mtime_ns, size_bytes
    try:
        with open(module_file, "r", encoding="utf-8") as f:
            source = f.read()
    except (OSError, UnicodeDecodeError):
        return frozenset()

    try:
        # Parse the source code into an AST
        tree = ast.parse(source)
    except SyntaxError:
        # Can't parse the source
        return frozenset()

    # Extract import statements using the AST visitor
    extractor = ImportStatementExtractor(module_name)
    extractor.visit(tree)

    return frozenset(extractor.modules)

def missing_memory_type_error(func_name: str, step_name: str) -> str:
    active_app = Application.active()
    return (
        f"Function '{func_name}' in step '{step_name}' needs memory type decorator (@numpy, @cupy, @torch, etc.)\n"
        f"\n"
        f"💡 SOLUTION: Use {active_app.display_name} registry functions instead of raw external library functions:\n"
        f"\n"
        f"✅ CORRECT:\n"
        f"   from {active_app.function_registry_module} import get_function\n"
        f"   {func_name}_func = get_function('<library>:{func_name}')\n"
        f"   step = FunctionStep(func={func_name}_func, name='{step_name}')\n"
        f"\n"
        f"📋 Available functions: query the function catalog for canonical IDs"
    )


def missing_external_library_error(
    func_name: str,
    step_name: str,
    module_name: str,
    install_command: str | None = None,
) -> str:
    error_msg = (
        f"Function '{func_name}' in step '{step_name}' requires external library '{module_name}' which is not installed.\n"
        f"\n"
        f"💡 SOLUTION: Install the required library before compiling the pipeline.\n"
        f"\n"
    )
    if install_command:
        error_msg += f"Install with: {install_command}\n"
    return error_msg


def validate_external_library_installation(func: Callable, step_name: str) -> None:
    """Validate that external libraries required by a function are installed."""
    module_name = func.__module__
    if module_name is None:
        return

    top_level_package = module_name.split(".")[0]

    if top_level_package == Application.active().import_authority().package_name:
        for module_name_to_import in extract_import_statements(func):
            try:
                importlib.import_module(module_name_to_import)
            except ImportError as e:
                error_str = str(e)
                missing_module = module_name_to_import
                if "No module named" in error_str:
                    match = re.search(r"No module named '([^']+)'", error_str)
                    if match:
                        missing_module = match.group(1)
                raise ValueError(
                    missing_external_library_error(
                        func.__name__,
                        step_name,
                        missing_module,
                        f"pip install {missing_module}",
                    )
                ) from e
    else:
        try:
            importlib.import_module(module_name)
        except ImportError as e:
            error_str = str(e)
            missing_module = top_level_package
            if "No module named" in error_str:
                match = re.search(r"No module named '([^']+)'", error_str)
                if match:
                    missing_module = match.group(1)
            elif "cannot import name" in error_str or "cannot import" in error_str:
                missing_module = top_level_package
            raise ValueError(
                missing_external_library_error(
                    func.__name__,
                    step_name,
                    missing_module,
                    f"pip install {missing_module}",
                )
            ) from e


def normalized_group_by(
    group_by,
    variable_components,
    step_name: str,
    pattern,
):
    """Return pattern-aware grouping semantics for compiled execution."""
    variable_components = () if variable_components is None else variable_components
    if group_by is not None and any(
        axis in variable_components for axis in group_by.grouping_axes()
    ):
        if not pattern.is_grouped:
            return Ungrouped
        variable_component_names = tuple(
            component.name for component in variable_components
        )
        raise ValueError(
            f"Step '{step_name}' has invalid processing_config: "
            f"group_by={group_by.name} cannot also appear in "
            f"variable_components={variable_component_names}. "
            "variable_components declares the 3D stack axis; group_by "
            "declares grouping for the remaining stacks. Move one of these "
            "semantics to the owning module/callable declaration instead of "
            "overlapping them."
        )
    return group_by


def validate_pipeline(
    steps: List[Any],
    pipeline_context=None,
) -> None:
    """Validate memory type contracts and function patterns for all FunctionStep instances."""
    if not steps:
        logger.warning("No steps provided to validate_pipeline")
        return

    if pipeline_context is None:
        raise ValueError(
            "validate_pipeline requires a compiled ProcessingContext."
        )

    if not pipeline_context.step_plans:
        raise AssertionError(
            "Clause 101 Violation: Step plans must be initialized before "
            "validate_pipeline."
        )

    sample_step_index = next(iter(pipeline_context.step_plans.keys()))
    sample_plan = pipeline_context.step_plans[sample_step_index]
    sample_plan.require_materialization_backends()

    dataset_scope_started = False

    for i, step in enumerate(steps):
        dataset_scope_started = step.validate_contract_in_pipeline(
            i,
            pipeline_context,
            dataset_scope_started,
            _validate_function_step_in_pipeline,
        )


def _validate_function_step_in_pipeline(
    step: FunctionStep,
    i: int,
    pipeline_context,
    dataset_scope_started: bool,
) -> bool:
    if i not in pipeline_context.step_plans:
        raise AssertionError(
            f"Clause 101 Violation: Step {step.name} (index: {i}) missing from step_plans."
        )
    step_plan = pipeline_context.step_plans[i]
    compiled_pattern = step_plan.require_compiled_function_pattern()
    try:
        execution_scope = compiled_pattern.execution_scope
        if execution_scope.spans_dataset:
            dataset_scope_started = True
        elif dataset_scope_started:
            raise ValueError(
                f"Axis-scoped FunctionStep {step.name!r} cannot follow a "
                "dataset-scoped FunctionStep. Dataset execution is terminal."
            )
        validate_compiled_step_plan(step_plan)
        input_type, output_type = validate_compiled_function_pattern(
            step_plan.compiled_function_pattern,
            step_plan.step_name,
        )
    except ValueError as exc:
        raise ValueError(
            f"FunctionStep {step_plan.step_name!r} (index: {i}) failed "
            f"compile-time contract validation: {exc}"
        ) from exc
    step_plan.input_memory_type = input_type
    step_plan.output_memory_type = output_type
    return dataset_scope_started


def validate_compiled_step_plan(step_plan) -> None:
    """Validate FunctionStep structure from the compiled plan SSOT."""
    step_name = step_plan.step_name
    compiled_pattern = step_plan.compiled_function_pattern
    invocations = tuple(compiled_pattern.iter_invocations())
    contracts = tuple(invocation.contract for invocation in invocations)
    validate_artifact_input_scope_availability(step_plan)
    if compiled_pattern.execution_scope.spans_dataset:
        if compiled_pattern.is_grouped:
            raise ValueError(
                f"Dataset-scoped FunctionStep {step_name!r} cannot use a dict pattern."
            )
        if not isinstance(step_plan.main_input_dependency, NoMainFlowInput):
            raise ValueError(
                f"Dataset-scoped FunctionStep {step_name!r} must compile with "
                "NoMainFlowInput()."
            )
        validate_dataset_callable_contracts(contracts, step_name)
        for invocation in invocations:
            if invocation.runtime_parameter_bindings:
                raise ValueError(
                    f"Dataset-scoped callable "
                    f"{invocation.contract.function_name!r} in step "
                    f"{step_name!r} cannot use axis runtime parameter "
                    "bindings."
                )
        return
    _validate_step_axes(
        variable_components=tuple(step_plan.variable_components or ()),
        step_name=step_name,
        group_by=step_plan.group_by,
        pattern=compiled_pattern,
        contracts=contracts,
        invocation_groups=tuple(group.invocations for group in compiled_pattern.groups),
    )


def validate_artifact_input_scope_availability(step_plan) -> None:
    """Require one exact validated projection for every invocation input edge."""
    compiled_pattern = step_plan.compiled_function_pattern
    compiled_pattern.artifact_input_edges_by_key()
    for invocation in compiled_pattern.iter_invocations():
        invocation.select_inputs(step_plan.artifact_inputs)
        for edge in invocation.artifact_input_edges:
            edge.validate_scope_availability(
                spans_dataset=invocation.contract.execution_scope.spans_dataset
            )


def validate_grouped_pattern_keys(
    pattern,
    group_by,
    step_name: str,
    orchestrator,
    *,
    resolved_config=None,
    step_index: int | None = None,
    skip_dataset_scoped: bool = False,
) -> None:
    """Validate grouped dict-pattern keys against orchestrator component values."""
    if pattern is None or not pattern.is_grouped:
        return
    if group_by is None or not group_by.grouping_axes():
        return
    if (
        skip_dataset_scoped
        and FunctionStepExecutionScope.require_uniform(
            (item.contract for item in pattern.iter_items())
        ).spans_dataset
    ):
        return
    result = ValidationResult.validate_dict_pattern_keys(
        pattern,
        group_by,
        step_name,
        orchestrator,
        resolved_config=resolved_config,
    )
    if not result.is_valid:
        if step_index is not None:
            raise ValueError(
                f"FunctionStep {step_name!r} (index: {step_index}) failed "
                f"compile-time contract validation: {result.error_message}"
            )
        raise ValueError(result.error_message)


def validate_compiled_function_pattern(
    compiled_pattern,
    step_name: str,
) -> Tuple[str | None, str | None]:
    """Validate memory contracts from the compiled function-pattern graph."""
    invocations = tuple(compiled_pattern.iter_invocations())
    if not invocations:
        raise ValueError(
            f"No valid functions found in compiled pattern for step {step_name}"
        )

    if compiled_pattern.execution_scope.spans_dataset:
        validate_dataset_callable_contracts(
            tuple(invocation.contract for invocation in invocations),
            step_name,
        )
        return None, None

    input_type, _output_type = _validate_invocation_contract(
        invocations[0],
        step_name,
    )
    for invocation in invocations[1:]:
        _validate_invocation_contract(invocation, step_name)

    return input_type, invocations[-1].output_memory_type


def validate_dataset_callable_contracts(
    contracts: Sequence[Any],
    step_name: str,
) -> None:
    """Require the exact generic ABI for dataset-scoped callables."""
    for contract in contracts:
        validate_external_library_installation(contract.func, step_name)
        runtime_callable, parameter_bindings = contract.validate_dataset_scoped_abi(
            step_name,
            RuntimeArtifactBatch,
        )
        try:
            resolved_hints = get_type_hints(runtime_callable)
        except Exception as exc:
            raise ValueError(
                f"Cannot resolve {contract.function_name!r} dataset runtime "
                "parameter annotations."
            ) from exc
        for expected_type, parameter_name in parameter_bindings:
            annotation = resolved_hints.get(parameter_name)
            if annotation is not expected_type:
                raise TypeError(
                    f"Dataset-scoped callable {contract.function_name!r} in step "
                    f"{step_name!r} parameter {parameter_name!r} must be "
                    f"annotated {expected_type.__name__}."
                )


def _validate_invocation_contract(invocation, step_name: str) -> Tuple[str, str]:
    """Validate one compiled invocation's callable contract."""
    return _validate_callable_memory_contract(
        invocation.contract,
        step_name,
        callable_label=(
            f"{invocation.contract.function_name}"
            f"[{invocation.key.group_key}:{invocation.key.position}]"
        ),
    )


def _validate_callable_memory_contract(
    contract,
    step_name: str,
    *,
    callable_label: str | None = None,
) -> Tuple[str, str]:
    """Validate every declared memory role for one callable contract."""
    validate_external_library_installation(contract.func, step_name)

    input_type = contract.input_memory_type
    output_type = contract.output_memory_type
    if input_type is None or output_type is None:
        raise ValueError(missing_memory_type_error(contract.function_name, step_name))
    input_type, output_type = contract.require_memory_types(
        callable_label=callable_label,
    )
    contract.require_execution_memory_type(step_name=step_name)
    return input_type, output_type


def validate_allowed_group_by(
    group_by,
    contracts: Sequence[Any],
    step_name: str,
) -> None:
    """Reject group_by axes outside a callable's declared allowed roles."""
    resolved_group_by = Ungrouped if group_by is None else group_by
    grouping_axes = resolved_group_by.grouping_axes()
    if not grouping_axes:
        return
    for contract in contracts:
        allowed = contract.allowed_group_by_roles
        if not allowed:
            continue
        if all(
            any(issubclass(axis, role) for role in allowed)
            for axis in grouping_axes
        ):
            continue
        allowed_names = ", ".join(role.__name__ for role in allowed)
        raise ValueError(
            f"Step '{step_name}' callable '{contract.function_name}' allows "
            f"group_by axes with role {allowed_names}; resolved "
            f"{resolved_group_by.name}."
        )


def _validate_required_axis_roles(
    variable_components: tuple[type[Axis], ...],
    step_name: str,
    contracts: Sequence[Any],
) -> None:
    """Require the step's variable axes to cover each callable's roles."""
    for contract in contracts:
        missing = tuple(
            role
            for role in contract.required_axis_roles
            if not any(issubclass(axis, role) for axis in variable_components)
        )
        if not missing:
            continue
        family = AxisFamily.active()
        required = ", ".join(
            f"{role.__name__} "
            f"({', '.join(axis.name for axis in family.with_role(role)) or 'none'})"
            for role in missing
        )
        actual = ", ".join(component.name for component in variable_components)
        raise ValueError(
            f"Step '{step_name}' callable '{contract.function_name}' requires "
            f"variable_components with role {required}; resolved "
            f"{actual or 'none'}."
        )


def _validate_processing_contract_chain(
    variable_components: tuple[type[Axis], ...],
    step_name: str,
    invocation_groups: Sequence[Sequence[Any]],
) -> None:
    """Validate stack requirements against prior transforms in each chain."""
    starts_with_stack = bool(variable_components)
    for invocations in invocation_groups:
        stack_available = starts_with_stack
        collapsed_by = None
        for invocation in invocations:
            requirement = invocation.contract.variable_component_stack_requirement
            func = (
                invocation.contract.func
                if callable(invocation.contract.func)
                else None
            )
            requires_stack = requirement is not None and requirement.is_required(
                VariableComponentStackRequirementRequest(
                    func=func,
                    kwargs=invocation.kwargs_dict,
                )
            )
            if requires_stack and not stack_available:
                if collapsed_by is not None:
                    raise ValueError(
                        f"Step '{step_name}' callable "
                        f"'{invocation.contract.function_name}' requires a real "
                        "variable-component stack, but earlier callable "
                        f"'{collapsed_by.contract.function_name}' collapsed the "
                        "leading plane axis. Reorder the callable chain or enable "
                        "the callable's declared slice-by-slice mode."
                    )
                processing_contract = invocation.contract.processing_contract
                contract_label = (
                    type(requirement).__name__
                    if processing_contract is None
                    else processing_contract.key
                )
                raise ValueError(
                    f"Step '{step_name}' callable "
                    f"'{invocation.contract.function_name}' uses "
                    f"{contract_label} stack semantics but resolved "
                    "variable_components none. Full-stack processing contracts "
                    "require at least one variable component so each invocation "
                    "receives a real stack axis."
                )
            stack_available, collapsed_by = (
                invocation.contract.advance_stack_availability(
                    stack_available,
                    collapsed_by,
                    invocation,
                )
            )


def _validate_step_axes(
    *,
    variable_components: tuple[type[Axis], ...],
    step_name: str,
    group_by,
    pattern,
    contracts: Sequence[Any],
    invocation_groups: Sequence[Sequence[Any]],
):
    """Normalize group_by and validate all variable_components/axis contracts."""
    resolved_group_by = normalized_group_by(
        group_by,
        variable_components,
        step_name,
        pattern,
    )
    validation_result = ValidationResult.validate_step(
        AxisFamily.active(),
        variable_components,
        Ungrouped if resolved_group_by is None else resolved_group_by,
        pattern.is_grouped,
        step_name,
    )
    if not validation_result.is_valid:
        raise ValueError(validation_result.error_message)
    _validate_required_axis_roles(variable_components, step_name, contracts)
    _validate_processing_contract_chain(
        variable_components,
        step_name,
        invocation_groups,
    )
    validate_allowed_group_by(resolved_group_by, contracts, step_name)
    return resolved_group_by
