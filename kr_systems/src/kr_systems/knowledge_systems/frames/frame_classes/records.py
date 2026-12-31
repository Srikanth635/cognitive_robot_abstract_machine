"""
Dataclasses as JSON: writing them, reading them back, and the schema a language model has
to answer in.
"""

from __future__ import annotations

import dataclasses
import enum
import types
import typing

from kr_systems import violations

from kr_systems.knowledge_systems.frames.frame_classes.values import plain


__all__ = ["documented", "json_schema", "pack", "unpack", "violations"]


def documented(doc: str, is_optional: bool = False, **options) -> typing.Any:
    """
    A dataclass field with an explanation for whoever has to fill it in.

    :param is_optional: whether it can be left out instead of being null.
    """
    return dataclasses.field(metadata={"doc": doc, "is_optional": is_optional}, **options)


def pack(record: typing.Any) -> typing.Any:
    """A dataclass, or a container of them, as JSON-ready data.  What can be left out is, if there is nothing to say."""
    if dataclasses.is_dataclass(record):
        values = {f: getattr(record, f.name) for f in dataclasses.fields(record)}
        return {f.name: pack(v) for f, v in values.items() if v not in (None, ()) or not f.metadata.get("is_optional")}
    if isinstance(record, enum.Enum):
        return record.value
    if isinstance(record, float | str):
        return plain(record)
    if isinstance(record, dict):
        return {key: pack(value) for key, value in record.items()}
    if isinstance(record, list | tuple):
        return [pack(value) for value in record]
    return record


def unpack(kind: typing.Any, data: typing.Any) -> typing.Any:
    """The reverse of :func:`pack`, guided by the type annotations."""
    origin, arguments = typing.get_origin(kind), typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):
        if float in arguments and isinstance(data, int) and not isinstance(data, bool):
            return float(data)
        records = [a for a in arguments if dataclasses.is_dataclass(a) or typing.get_origin(a)]
        return unpack(records[0], data) if records and data is not None else data
    if origin is tuple:
        return tuple(unpack(arguments[0], item) for item in data)
    if origin is list:
        return [unpack(arguments[0], item) for item in data]
    if origin is dict:
        return {key: unpack(arguments[1], value) for key, value in data.items()}
    if dataclasses.is_dataclass(kind):
        hints = typing.get_type_hints(kind)
        return kind(**{name: unpack(hints[name], value) for name, value in data.items()})
    if isinstance(kind, type) and issubclass(kind, enum.Enum):
        return kind(data)
    if kind is float and isinstance(data, int) and not isinstance(data, bool):
        return float(data)
    return data


def json_schema(kind: typing.Any, leave_out: tuple[str, ...] = ()) -> dict[str, typing.Any]:
    """
    The JSON schema of a dataclass.  Field documentation comes from ``metadata['doc']``.

    :param leave_out: names of fields that it is not to have, on any level.
    """
    origin, arguments = typing.get_origin(kind), typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):
        return {"anyOf": [json_schema(a, leave_out) for a in arguments]}
    if origin in (tuple, list):
        return {"type": "array", "items": json_schema(arguments[0], leave_out)}
    if dataclasses.is_dataclass(kind):
        hints = typing.get_type_hints(kind)
        properties, required = {}, []
        for f in dataclasses.fields(kind):
            if f.name in leave_out:
                continue
            doc = {"description": f.metadata["doc"]} if "doc" in f.metadata else {}
            hint = hints[f.name]
            if f.metadata.get("is_optional"):
                if typing.get_origin(hint) is not tuple:
                    hint = next(a for a in typing.get_args(hint) if a is not type(None))
            else:
                required.append(f.name)
            properties[f.name] = {**json_schema(hint, leave_out), **doc}
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }
    names = {str: "string", bool: "boolean", float: "number", type(None): "null"}
    return {"type": names[kind]}
