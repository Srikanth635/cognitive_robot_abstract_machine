"""
Written instructions on disk, found again by when they were written.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.adapters.json_serializer import DataclassJSONSerializer, from_json

from llm_reasoner.planner.instructions import WrittenInstructions


# %% names
class StoredInstructionFile(StrEnum):
    """
    The files one stored set of instructions is made of.
    """

    INSTRUCTIONS = "instructions.json"
    """
    The instructions, with where they come from.
    """


# %% the store
@dataclass(kw_only=True)
class InstructionStore:
    """
    Written instructions on disk, one directory each.

    .. note:: A store has a directory of its own: it reads every subdirectory in it as
        one set of instructions it keeps.
    """

    directory: Path
    """
    The directory holding one subdirectory per set of instructions.
    """

    def keep(self, *, instructions: WrittenInstructions) -> None:
        """
        Stores the instructions, in place of what is stored under their identifier.
        """
        location = self.directory / instructions.record_id
        location.mkdir(parents=True, exist_ok=True)
        (location / StoredInstructionFile.INSTRUCTIONS).write_text(
            json.dumps(DataclassJSONSerializer.to_json(instance=instructions), indent=2)
        )

    def kept(self) -> list[WrittenInstructions]:
        """
        :return: Every stored set of instructions, the oldest first.
        """
        if not self.directory.exists():
            return []
        return sorted(
            (
                from_json(json.loads(file.read_text()))
                for file in self.directory.glob(
                    f"*/{StoredInstructionFile.INSTRUCTIONS}"
                )
            ),
            key=lambda instructions: instructions.created_at,
        )
