"""The form of an answer as a JSON schema: how to write one down, and how to tell whether an answer keeps it."""

from __future__ import annotations

import typing
from collections.abc import Iterable

Schema = dict[str, typing.Any]

NUMBER: Schema = {"type": "number"}
TEXT: Schema = {"type": "string"}


def record(optional: Schema | None = None, **fields: Schema) -> Schema:
    """
    An object with exactly these fields.

    :param optional: fields that may be left out.
    """
    return {
        "type": "object",
        "properties": fields | (optional or {}),
        "required": [*fields],
        "additionalProperties": False,
    }


def list_of(**fields: Schema) -> Schema:
    """A list of such objects."""
    return {"type": "array", "items": record(**fields)}


def one_of(words: Iterable[str]) -> Schema:
    return {"type": "string", "enum": [str(word) for word in words]}


def violations(schema: dict[str, typing.Any], data: typing.Any, where: str = "The answer") -> list[str]:
    """How data departs from a schema, as sentences that a model can act on."""
    if options := schema.get("anyOf"):
        found = [violations(option, data, where) for option in options]
        return [] if [] in found else max(found, key=lambda problems: _is_closer(problems, where))
    if "enum" in schema and data not in schema["enum"]:
        return [f"{where} must be one of {', '.join(map(str, schema['enum']))}, not {data!r}."]
    types_ = {"string": str, "boolean": bool, "number": (int, float), "null": type(None), "array": list, "object": dict}
    names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    fits = [n for n in names if isinstance(data, types_[n]) and not (n == "number" and isinstance(data, bool))]
    if not fits:
        return [f"{where} must be a {' or '.join(names)}."]
    if isinstance(data, list):
        return [
            p for i, item in enumerate(data, start=1) for p in violations(schema["items"], item, f"{where}, item {i}")
        ]
    if isinstance(data, dict):
        properties = schema["properties"]
        problems = [f"{where} lacks {name}." for name in schema["required"] if name not in data]
        problems += [f"{where} has no place for {name}." for name in data if name not in properties]
        for name, value in data.items():
            if name in properties:
                problems += violations(properties[name], value, name if where == "The answer" else f"{where}, {name}")
        return problems
    return []


def _is_closer(problems: list[str], where: str) -> bool:
    """Whether data was at least of the right type for one option, so that its problems are the ones to report."""
    return not problems[0].startswith(f"{where} must be a ")
