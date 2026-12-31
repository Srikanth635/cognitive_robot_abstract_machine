"""The words of a household as they are written down in ``words.json``: what else things and actions are called, and what is meant by it."""

from __future__ import annotations

import functools
import typing
from pathlib import Path

from kr_systems.knowledge_systems.frames.boundary.files import read_json


@functools.cache
def household_words() -> dict[str, typing.Any]:
    return read_json(Path(__file__).with_name("words.json"))
