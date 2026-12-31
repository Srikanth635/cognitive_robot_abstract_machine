"""What is to be said about an input besides its frames."""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.representation import RoleChoice


@dataclass(kw_only=True)
class Report:
    instruction: str
    reason: str = ""
    """Why it was not understood, if it was not."""
    questions: int = 0
    """How often a person was asked."""
    assumptions: list[str] = field(default_factory=list)
    """What the instruction left open, and which defaults filled it."""
    surprises: list[str] = field(default_factory=list)
    """How the room differs from what its scene frame expects."""
    excuses: list[str] = field(default_factory=list)
    """What was accepted although it is not quite as expected, and changes of mind."""
    learned: list[str] = field(default_factory=list)
    choices: list[RoleChoice] = field(default_factory=list)
    """Who could play the roles that were left open."""
