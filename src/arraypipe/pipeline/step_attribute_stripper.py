"""
Step attribute stripper for OpenHCS.

This module provides the StepAttributeStripper class, which is responsible for
stripping all attributes from Step instances after planning, ensuring that steps
are attribute-less shells that operate solely via the processing context.

Doctrinal Clauses:
- Clause 12 — Absolute Clean Execution
- Clause 66 — Immutability After Construction
- Clause 88 — No Inferred Capabilities
- Clause 245 — Plan Context Supremacy
- Clause 503 — Cognitive Load Transfer
"""
from __future__ import annotations


from collections.abc import Mapping, Sequence
import logging

from arraypipe.steps.abstract import AbstractStep



logger = logging.getLogger(__name__)

# Error messages for doctrinal violations
ERROR_ATTRIBUTE_DELETION_FAILED = (
    "Clause 66 Violation: Failed to delete attribute '{0}' from step '{1}'. "
    "All attributes must be stripped after planning."
)

ERROR_RESERVED_ATTRIBUTE = (
    "Clause 245 Violation: Step '{0}' has reserved attribute '{1}' that cannot be deleted. "
    "This indicates a design flaw in the step implementation."
)


def _class_defines_attribute(step_type: type, attr: str) -> bool:
    """Return true when the attribute is declared on the class hierarchy."""
    return any(attr in vars(cls) for cls in step_type.__mro__)


def _slot_names(step_type: type) -> frozenset[str]:
    """Collect slots declared on a class hierarchy without runtime probing."""
    slots: set[str] = set()
    for cls in step_type.__mro__:
        class_vars = vars(cls)
        if "__slots__" not in class_vars:
            continue
        raw_slots = class_vars["__slots__"]
        if isinstance(raw_slots, str):
            slots.add(raw_slots)
        else:
            slots.update(str(slot) for slot in raw_slots)
    return frozenset(slots)


def strip_step_attributes(
    steps: Sequence[AbstractStep],
    step_plans: Mapping[int, object] | None = None,
) -> None:
    """Strip all attributes from Step instances after planning."""
    if not steps:
        logger.warning("No steps provided to strip_step_attributes")
        return

    for step in steps:
        step_name = str(step.name)
        step_type = type(step)
        slot_names = _slot_names(step_type)
        attributes = set(vars(step).keys())
        logger.debug("Stripping %d attributes from step '%s': %s", len(attributes), step_name, attributes)

        for attr in list(attributes):
            try:
                delattr(step, attr)
            except (AttributeError, TypeError) as e:
                if _class_defines_attribute(step_type, attr) and not slot_names:
                    logger.debug("Skipping class attribute/method '%s' on step '%s'", attr, step_name)
                    continue
                if attr in slot_names:
                    raise RuntimeError(ERROR_RESERVED_ATTRIBUTE.format(step_name, attr)) from e
                raise ValueError(ERROR_ATTRIBUTE_DELETION_FAILED.format(attr, step_name)) from e

        remaining_attrs = set(vars(step).keys())
        if remaining_attrs:
            raise ValueError(
                f"Clause 66 Violation: Step '{step_name}' still has attributes after stripping: {remaining_attrs}. "
                "All attributes must be stripped after planning."
            )
        logger.info("Successfully stripped all attributes from step '%s'", step_name)
