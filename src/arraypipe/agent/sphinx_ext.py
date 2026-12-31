"""Sphinx directive projecting declaration-derived configuration references."""

from __future__ import annotations

import operator

from arraypipe.agent.services.knowledge_document_projection import (
    config_reference_directive_name,
    expand_config_reference_directives,
)


def setup(app: object) -> dict[str, object]:
    """Register the active application's ``<app>-config-reference`` Sphinx directive."""
    from docutils.parsers.rst import Directive

    class ArrayPipeConfigReferenceDirective(Directive):
        """Insert owner-derived configuration reference RST into the document stream."""

        required_arguments = 1
        optional_arguments = 0
        final_argument_whitespace = False
        has_content = False

        def run(self) -> list[object]:
            config_name = self.arguments[0].strip()
            source = self.state.document.current_source or f"<{self.name}>"
            expanded = list(
                expand_config_reference_directives((f".. {self.name}:: {config_name}",))
            )
            self.state_machine.insert_input(expanded, source)
            return []

    add_directive = operator.attrgetter("add_directive")(app)
    add_directive(config_reference_directive_name(), ArrayPipeConfigReferenceDirective)
    return {
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
