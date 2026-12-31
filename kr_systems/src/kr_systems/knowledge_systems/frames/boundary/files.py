"""
Reading and writing JSON files that must not be lost.
"""

from __future__ import annotations

import json
import os
import typing
from pathlib import Path

from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FileError


def read_json(path: Path) -> dict[str, typing.Any]:
    """
    :raises FileError: if it is not a file that :func:`write_json` could have written.
    """
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise FileError(f"{path} cannot be read: {error}.") from error
    if not isinstance(data, dict):
        raise FileError(f"{path} cannot be read: it holds a {type(data).__name__}, not an object.")
    return data


def write_json(path: Path, data: dict[str, typing.Any]) -> None:
    """
    All of it or nothing: if this is interrupted, the file is as it was before.

    :raises FileError: if there can be no such file.
    """
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(temporary, path)
    except OSError as error:
        raise FileError(f"{path} cannot be written: {error}.") from error
