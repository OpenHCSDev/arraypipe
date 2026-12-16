from __future__ import annotations

from typing import Sequence

from arraypipe.dataset_sources.source_binding_roles import MatchedSource
from arraypipe.dataset_sources.source_bindings import NamedSourceBinding
from arraypipe.dataset_sources.source_matching import source_filters_match
from arraypipe.source.source_pattern_resolution import (
    SourceCandidatePath,
    SourcePatternResolutionContext,
)



def selector_bindings(
    bindings: Sequence[NamedSourceBinding],
) -> tuple[NamedSourceBinding, ...]:
    """Return required bindings that need selector resolution."""
    return tuple(
        binding
        for binding in bindings
        if binding.required and binding.requires_selector_resolution
    )


def candidate_represents_complete_source_set(
    candidate: SourceCandidatePath,
    *,
    bindings: Sequence[NamedSourceBinding],
    source_context: SourcePatternResolutionContext,
) -> bool:
    """Return whether one anchor resolves every required source alias."""
    required_bindings = tuple(binding for binding in bindings if binding.required)
    return bool(required_bindings) and all(
        source_binding_matches(
            candidate,
            binding=binding,
            source_context=source_context,
        )
        for binding in required_bindings
    )


def execution_anchor_bindings(
    bindings: Sequence[NamedSourceBinding],
    *,
    source_context: SourcePatternResolutionContext,
) -> tuple[NamedSourceBinding, ...]:
    """Return declarations resolvable at the execution-anchor boundary."""
    resolvable_bindings = (
        tuple(binding for binding in bindings if binding.required)
        if source_context.source_projections_by_virtual_path
        else selector_bindings(bindings)
    )
    return tuple(
        binding
        for binding in resolvable_bindings
        if binding.source_set_role is MatchedSource
    )


def source_binding_matches(
    candidate: SourceCandidatePath,
    *,
    binding: NamedSourceBinding,
    source_context: SourcePatternResolutionContext,
) -> bool:
    candidate_view = source_context.candidate(candidate)
    if not candidate_view.matches_source_binding_projection(binding):
        return False
    selector = binding.selector
    if not any(
        source_filters_match(path, selector.filters)
        for path in candidate_view.filter_paths()
    ):
        return False

    if not selector.components and not selector.metadata:
        return True

    return selector.metadata_candidates_match(candidate_view.metadata())


def compatible_source_candidates(
    candidates: Sequence[SourceCandidatePath],
    *,
    bindings: Sequence[NamedSourceBinding],
    source_context: SourcePatternResolutionContext,
) -> tuple[SourceCandidatePath, ...]:
    projection_candidates = tuple(
        candidate
        for candidate in candidates
        if not bindings
        or any(
            source_context.candidate_matches_source_binding_projection(
                candidate,
                binding,
            )
            for binding in bindings
        )
    )
    resolved_selector_bindings = selector_bindings(bindings)
    if not resolved_selector_bindings:
        return projection_candidates
    return tuple(
        candidate
        for candidate in projection_candidates
        if any(
            source_binding_matches(
                candidate,
                binding=binding,
                source_context=source_context,
            )
            for binding in resolved_selector_bindings
        )
    )
