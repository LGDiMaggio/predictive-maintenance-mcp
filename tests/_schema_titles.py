"""Compare tool schemas without the titles that are generated, not written.

Up to mcp 2.3 the schemas in ``tools/list`` carry a title for every field,
made by pydantic from the field's name ("Shaft Speed Hz" for
``shaft_speed_hz``), and one for each model the SDK builds around a tool's
arguments or result. mcp 2.4.0 leaves both out. They repeat a name the schema
already has, so a comparison that has to hold on every supported SDK drops
exactly those and nothing else: a title someone wrote stays, and so does the
title of the project's own models.
"""

from typing import Any

from pydantic.json_schema import GenerateJsonSchema

_generated_field_title = GenerateJsonSchema().get_title_from_name


def without_generated_titles(schema: Any, tool: str) -> Any:
    """A copy of one tool's schema without its generated titles.

    Args:
        schema: The input or output schema, or None when the tool has none.
        tool: The tool's name; the SDK's model titles are made from it.
    """
    cleaned = _without_field_titles(schema)
    if isinstance(cleaned, dict) and cleaned.get("title") in (
        f"{tool}Arguments",
        f"{tool}Output",
        f"{tool}DictOutput",
    ):
        del cleaned["title"]
    return cleaned


def _without_field_titles(node: Any) -> Any:
    if isinstance(node, list):
        return [_without_field_titles(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned = {key: _without_field_titles(value) for key, value in node.items()}
    properties = cleaned.get("properties")
    if isinstance(properties, dict):
        for name, field in properties.items():
            generated = _generated_field_title(name)
            if isinstance(field, dict) and field.get("title") == generated:
                del field["title"]
    return cleaned
