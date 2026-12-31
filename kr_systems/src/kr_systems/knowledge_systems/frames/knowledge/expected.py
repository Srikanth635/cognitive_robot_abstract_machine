"""
What holds for nearly everything in a family, so that the opposite needs a second look.  It is only held against what a language model
says and shown nowhere.  A frame does not say that a spoon cannot be eaten, since nobody would ask.

It is in ``expected.json``.  Claude wrote it down from general knowledge.  Like the library, it describes ordinary things, and there are exceptions to it.
"""

from __future__ import annotations

from pathlib import Path

from kr_systems.knowledge_systems.frames.boundary.files import read_json

_WRITTEN = read_json(Path(__file__).with_name("expected.json"))

EXPECTED: dict[str, dict[str, bool]] = _WRITTEN["expected"]
"""What is said of a closer family counts instead of what is said of a wider one."""

IN_GENERAL: tuple[str, ...] = tuple(_WRITTEN["in_general"])
"""What is said of these has more exceptions than the rest."""

FOR_USE_ONLY: tuple[str, ...] = tuple(_WRITTEN["for_use_only"])
"""Where things are put for a while, or end up, but are not kept."""

CUTS: tuple[str, ...] = tuple(_WRITTEN["cuts"])
"""Whatever has one of these at the end of its name is sharp."""
