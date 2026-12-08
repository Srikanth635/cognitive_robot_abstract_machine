"""
The store written instructions are kept in.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_reasoner.planner.instruction_store import InstructionStore
from llm_reasoner.planner.instructions import InstructionStep, WrittenInstructions


# %% keeping and reading back
def written_at(*, created_at: str) -> WrittenInstructions:
    """
    :return: Instructions written at the given time.
    """
    return WrittenInstructions(
        task="set a table for two",
        steps=[
            InstructionStep(instruction="Put a plate in front of each seat.", detail="")
        ],
        assumptions=["The meal is an everyday one."],
        result="Each of the two seats has a plate.",
        client_identity="a model",
        repairs=0,
        created_at=created_at,
    )


@pytest.fixture
def store(tmp_path: Path) -> InstructionStore:
    """
    :return: A store with a directory of its own, which does not exist yet.
    """
    return InstructionStore(directory=tmp_path / "instructions")


def test_a_store_nothing_was_kept_in_holds_nothing(store: InstructionStore) -> None:
    assert store.kept() == []


def test_kept_instructions_are_read_back_as_they_were_written(
    store: InstructionStore,
) -> None:
    written = written_at(created_at="2026-12-08T10:00:00+00:00")

    store.keep(instructions=written)

    assert store.kept() == [written]


def test_kept_instructions_are_listed_the_oldest_first(store: InstructionStore) -> None:
    later = written_at(created_at="2026-12-08T11:00:00+00:00")
    earlier = written_at(created_at="2026-12-08T10:00:00+00:00")

    store.keep(instructions=later)
    store.keep(instructions=earlier)

    assert store.kept() == [earlier, later]
