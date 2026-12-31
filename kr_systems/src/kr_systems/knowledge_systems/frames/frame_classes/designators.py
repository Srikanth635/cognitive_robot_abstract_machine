"""
How things are referred to before it is known which individual is meant.  "The cup" and
"two cups" are designators.  Which cups those turn out to be is decided when some are seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.slots import Value

Having = tuple[tuple[str, Value], ...]
"""What is said of a thing to tell which one is meant: the red one is ``("colour", "red")``."""


@dataclass(frozen=True, kw_only=True)
class Designator:
    """
    Something of a kind.  Equal designators mean the same individual throughout an
    instruction, and different ones mean different individuals.
    """

    kind: str
    tag: str = ""
    """Tells several of a kind apart: the second of two cups, or the cup for seat 2."""
    is_fixed: bool = False
    """It means one individual, whatever that turns out to be: the thing in the way."""
    having: Having = ()
    is_definite: bool = field(default=False, compare=False)
    """Somebody has a certain one in mind, as in 'the cup' and unlike in 'a cup' or 'two cups'."""

    def __str__(self) -> str:
        said = [
            f"{value:g}" if isinstance(value, float) else str(value)
            for _, value in self.having
            if value not in (True, False)
        ]
        said += [slot for slot, value in self.having if value is True]
        said += [f"not {slot}" for slot, value in self.having if value is False]
        about = ", ".join([*said, *([self.tag] if self.tag else [])])
        return f"{self.kind} ({about})" if about else self.kind


@dataclass(kw_only=True)
class Bindings:
    """Which individual each designator turned out to be."""

    individuals: dict[Designator, str] = field(default_factory=dict)

    def individual(self, designator: Designator) -> str | None:
        return self.individuals.get(designator)

    def bind(self, designator: Designator, individual: str) -> None:
        self.individuals[designator] = individual

    def designator(self, individual: str) -> Designator | None:
        return next((d for d, name in self.individuals.items() if name == individual), None)

    def is_taken(self, individual: str) -> bool:
        return individual in self.individuals.values()

    def release(self, individual: str) -> None:
        """The individual is gone or no longer meant, so its designator may mean another one."""
        self.individuals = {d: name for d, name in self.individuals.items() if name != individual}

    def replace(self, individuals: dict[Designator, str]) -> None:
        self.individuals = dict(individuals)
