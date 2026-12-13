from __future__ import annotations

from typing import ClassVar

from arraypipe.mcp.dev_client_render_options import (
    CatalogRenderOptions,
    McpDevOutputRenderOptions,
)
from arraypipe.mcp.dev_client_rendering import McpDevOutputRenderer
from formbridge.bridge.dto import (
    UiLiveOverviewSection,
    UiLiveOverviewState,
    UiStateSurfaceCatalog,
    UiStateSurfaceDocument,
    UiStateSurfaceEnvelope,
    UiStateSurfaceSummary,
)
from formbridge.bridge.identities import (
    UiLiveOverviewStateSurfaceIdentityDeclaration,
    UiStateSurfaceIdentityDeclarationBase,
)
from python_introspect import dataclass_from_mapping


class UiStateSurfaceCatalogRenderer(McpDevOutputRenderer[CatalogRenderOptions]):
    """Compact renderer for UI state-surface catalogs."""

    output_contract = UiStateSurfaceCatalog
    render_options_type = CatalogRenderOptions

    @classmethod
    def render_payload(
        cls, payload: UiStateSurfaceCatalog, options: CatalogRenderOptions
    ) -> str:
        surfaces, visible = options.select(payload.surfaces, cls._surface_line)
        lines = [
            f"State surfaces: count={len(payload.surfaces)} matched={len(surfaces)} "
            f"shown={len(visible)}",
            *options.filter_lines(),
        ]
        if visible:
            lines.append("Surfaces:")
            lines.extend(cls._surface_line(surface) for surface in visible)
        if len(visible) < len(surfaces):
            lines.append(f"...<truncated {len(surfaces) - len(visible)} surfaces>")
        return "\n".join(lines)

    @classmethod
    def _surface_line(cls, surface: UiStateSurfaceSummary) -> str:
        return (
            f"- {surface.surface_id}: widget={surface.widget_id} "
            f"readable={surface.readable} "
            f"selection={surface.current_selection_count}/{surface.total_scope_count} "
            f"modes={cls.sequence_text(surface.supported_selection_modes)} "
            f"title={cls.quoted(surface.title)}"
        )


class UiStateSurfaceStateRenderer(McpDevOutputRenderer):
    """Presentation of one state surface's declared state record.

    A member declares the surface identity it presents and, as its
    ``output_contract``, the state DTO that surface's document carries.
    """

    surface_identity: ClassVar[type[UiStateSurfaceIdentityDeclarationBase]]

    @classmethod
    def for_surface_id(cls, surface_id: str) -> type[UiStateSurfaceStateRenderer] | None:
        return next(
            (
                renderer
                for renderer in McpDevOutputRenderer.__registry__.values()
                if issubclass(renderer, cls)
                and renderer.surface_identity.value == surface_id
            ),
            None,
        )

    @classmethod
    def state_from_document(cls, document: UiStateSurfaceDocument):
        contract = cls.output_contract
        if contract is None:
            raise TypeError(f"{cls.__name__} declares no output_contract.")
        return dataclass_from_mapping(contract, document.payload)

    @classmethod
    def revision_lines(cls, state: UiStateSurfaceEnvelope) -> tuple[str, ...]:
        lines = [f"Revision: {cls.text(state.current_revision_token)}"]
        lines.extend(
            cls.optional_lines(
                state.current_snapshot,
                lambda snapshot: (
                    f"Snapshot: {snapshot.index} {cls.quoted(snapshot.label)}",
                ),
            )
        )
        return tuple(lines)


class UiStateSurfaceRenderer(McpDevOutputRenderer):
    """State-surface documents, presented by the surface's state renderer."""

    output_contract = UiStateSurfaceDocument

    @classmethod
    def render_payload(
        cls, payload: UiStateSurfaceDocument, options: McpDevOutputRenderOptions
    ) -> str:
        summary = payload.summary
        state_renderer = UiStateSurfaceStateRenderer.for_surface_id(summary.surface_id)
        if state_renderer is not None:
            return state_renderer.render_payload(
                state_renderer.state_from_document(payload), options
            )
        lines = [
            f"Surface: {summary.surface_id}",
            f"Title: {summary.title}",
            f"Readable: {summary.readable}",
            f"Selection: {cls.text(payload.selection_mode)}",
            f"Revision: {cls.text(payload.current_revision_token)}",
        ]
        if not summary.readable:
            lines.append("Next: state-surfaces")
        return "\n".join(lines)


class UiLiveOverviewStateSurfaceRenderer(UiStateSurfaceStateRenderer):
    """Compact renderer for the live UI overview surface."""

    surface_identity = UiLiveOverviewStateSurfaceIdentityDeclaration
    output_contract = UiLiveOverviewState

    @classmethod
    def render_payload(
        cls, payload: UiLiveOverviewState, options: McpDevOutputRenderOptions
    ) -> str:
        lines = [
            f"UI live overview: sections={len(payload.sections)}",
            f"Revision: {cls.text(payload.current_revision_token)}",
        ]
        for section in payload.sections:
            lines.extend(cls._section_lines(section))
        return "\n".join(lines)

    @classmethod
    def _section_lines(cls, section: UiLiveOverviewSection) -> list[str]:
        metric_text = " ".join(
            f"{metric.label}={metric.value}" for metric in section.metrics
        )
        lines = [f"{section.title}: {section.summary} {metric_text}".rstrip()]
        for item in section.items:
            parts = [f"severity={item.severity}"]
            for label, value in (
                ("status", item.status),
                ("detail", item.detail),
                ("surface", item.source_surface_id),
                ("window", item.source_window_id),
            ):
                parts.extend(cls.optional_lines(value, lambda text: (f"{label}={text}",)))
            lines.append(f"- {item.label}: " + " ".join(parts))
        return lines
