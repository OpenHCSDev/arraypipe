"""Declaration-derived RST reference projection for application configuration."""

from __future__ import annotations

import re
from collections.abc import Iterable

from arraypipe.agent.dto.config import ConfigFieldSchema
from arraypipe.agent.services.config_declarations import agent_config_declaration_from_request
from arraypipe.application import Application


def _literal_values(values: Iterable[str]) -> str:
    return ", ".join(f"``{value}``" for value in values)


def _render_field(field: ConfigFieldSchema) -> tuple[str, ...]:
    description = " ".join((field.description or "").split())
    if not description:
        raise ValueError(
            "Configuration reference cannot render an undocumented field: "
            f"{field.path} ({field.declaring_type})"
        )
    if field.required:
        default_fact = "Default: required"
    elif field.default_repr is None:
        default_fact = "Default: ``None``"
    else:
        default_fact = f"Default: ``{field.default_repr}``"
    facts = [
        f"Type: ``{field.type_repr}``",
        default_fact,
    ]
    if field.enum_values:
        facts.append(f"Accepted values: {_literal_values(field.enum_values)}")
    if field.registry_values:
        facts.append(f"Registered values: {_literal_values(field.registry_values)}")
    if field.inheritable:
        facts.append("Inheritance: unresolved ``None`` inherits from the wider scope")
    if field.declaring_type:
        facts.append(f"Declared by: ``{field.declaring_type}``")
    return (
        f"``{field.path}``",
        f"  {description}",
        "",
        *(f"  * {fact}" for fact in facts),
        "",
    )


def _render_config_reference(config_name: str) -> tuple[str, ...]:
    declaration = agent_config_declaration_from_request(config_name)
    fields = tuple(
        field for field in declaration.reflected_fields() if not field.ui_hidden
    )
    config_type_name = declaration.display_name()
    roots = tuple(
        dict.fromkeys(re.split(r"[.\[]", field.path, maxsplit=1)[0] for field in fields)
    )
    fields_by_root = tuple(
        (
            root,
            tuple(
                candidate
                for candidate in fields
                if candidate.path == root
                or candidate.path.startswith(f"{root}.")
                or candidate.path.startswith(f"{root}[]")
            ),
        )
        for root in roots
    )
    standalone_fields = tuple(
        group_fields[0]
        for _, group_fields in fields_by_root
        if len(group_fields) == 1
    )
    groups = (
        *(
            ((f"{config_type_name}: root fields", standalone_fields),)
            if standalone_fields
            else ()
        ),
        *(
            (f"{config_type_name}: {root}", group_fields)
            for root, group_fields in fields_by_root
            if len(group_fields) > 1
        ),
    )
    rendered_groups = tuple(
        line
        for group_name, group_fields in groups
        for line in (
            group_name,
            "^" * len(group_name),
            "",
            *(line for field in group_fields for line in _render_field(field)),
        )
    )
    return (
        f"Configuration type: ``{config_type_name}``",
        "",
        f"Authoring path: ``{declaration.authoring_path}``",
        "",
        *rendered_groups,
    )


def expand_config_reference_directives(
    lines: tuple[str, ...],
) -> tuple[str, ...]:
    """Expand declared config-reference directives for non-Sphinx consumers."""

    directive = f"{Application.active().name}-config-reference"
    directive_pattern = re.compile(
        rf"\.\.\s+{re.escape(directive)}::(?:\s+(?P<config_name>\S+))?\s*"
    )
    matches = tuple(
        (index, match)
        for index, line in enumerate(lines)
        if (match := directive_pattern.fullmatch(line)) is not None
    )
    if not matches:
        return lines

    expanded: list[str] = []
    match_by_index = dict(matches)
    for index, line in enumerate(lines):
        match = match_by_index.get(index)
        if match is None:
            expanded.append(line)
            continue
        config_name = match.group("config_name")
        if config_name is None:
            raise ValueError(f"{directive} requires a config owner argument")
        expanded.extend(_render_config_reference(config_name))
    return tuple(expanded)
