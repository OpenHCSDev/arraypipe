from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable

from arraypipe.axes.axis_declarations import Axis, GroupingDeclaration
from arraypipe.orchestrator.orchestrator import PipelineOrchestrator
from formbridge.protocols.component_selection import ComponentSelectionProviderABC


class OrchestratorComponentSelectionProvider(ComponentSelectionProviderABC):
    """Discover grouping values and display names from the host orchestrator."""

    @abstractmethod
    def _get_current_orchestrator(self) -> PipelineOrchestrator | None:
        """Return the host's initialized orchestrator, or None when unavailable."""

    def is_grouped(self, group_by: type[GroupingDeclaration]) -> bool:
        return bool(group_by.grouping_axes())

    def grouping_label(self, group_by: type[GroupingDeclaration]) -> str:
        return group_by.name.replace("_", " ").title()

    def grouping_overlaps_variable_components(
        self,
        group_by: type[GroupingDeclaration],
        variable_components: Iterable[type[Axis]],
    ) -> bool:
        variable = tuple(variable_components)
        return any(axis in variable for axis in group_by.grouping_axes())

    @staticmethod
    def _grouping_axis(group_by: type[GroupingDeclaration]) -> type[Axis]:
        (axis,) = group_by.grouping_axes()
        return axis

    def has_components_available(self, group_by: type[GroupingDeclaration]) -> bool:
        """Check if components are available without fetching them all."""
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            return False
        return bool(orchestrator.get_component_keys(self._grouping_axis(group_by)))

    def get_component_keys(self, group_by: type[GroupingDeclaration]) -> list[str]:
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            raise RuntimeError(
                "Component selection requires an initialized orchestrator."
            )
        return orchestrator.get_component_keys(self._grouping_axis(group_by))

    def get_component_display_name(
        self, group_by: type[GroupingDeclaration], component_key: str
    ) -> str | None:
        orchestrator = self._get_current_orchestrator()
        if orchestrator is None:
            return None
        return orchestrator.metadata_cache.get_component_metadata(
            self._grouping_axis(group_by), component_key
        )
