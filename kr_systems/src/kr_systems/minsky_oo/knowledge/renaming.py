"""
Calls a frame by another name, everywhere in what was learned.
"""

from __future__ import annotations

import dataclasses
import enum
import typing

Record = typing.TypeVar("Record")

IN_WORDS = ("summary", "clause", "phrases", "because", "change", "words")
"""Fields that hold text for people, in which names stay as they were written."""


def renamed(record: Record, names: dict[str, str]) -> Record:
    """A copy with names replaced.  Frames are referred to by strings that are nothing but their name."""
    if isinstance(record, str):
        return names.get(record, record)
    if isinstance(record, enum.Enum) or isinstance(record, type):
        return record
    if dataclasses.is_dataclass(record):
        fields = [f.name for f in dataclasses.fields(record) if f.init and f.name not in IN_WORDS]
        values = {name: getattr(record, name) for name in fields}
        new = {name: renamed(value, names) for name, value in values.items()}
        changed = {name: value for name, value in new.items() if value != values[name]}
        return dataclasses.replace(record, **changed) if changed else record
    if isinstance(record, dict):
        return _merged([(renamed(key, names), renamed(value, names)) for key, value in record.items()])
    if isinstance(record, list | tuple | frozenset):
        return type(record)(renamed(value, names) for value in record)
    return record


def _merged(entries: list[tuple[typing.Any, typing.Any]]) -> dict[typing.Any, typing.Any]:
    """Where two keys have become one, lists are joined and counts are added.  Otherwise the first entry stays."""
    result: dict[typing.Any, typing.Any] = {}
    for key, value in entries:
        if key not in result:
            result[key] = value
        elif isinstance(value, list):
            result[key] = [*result[key], *(item for item in value if item not in result[key])]
        elif isinstance(value, int) and not isinstance(value, bool):
            result[key] += value
    return result
