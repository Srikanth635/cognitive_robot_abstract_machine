"""
What the steps of an action come down to if they are no actions themselves: holding, tilting, rubbing and so on.  Nobody asks
for a mere movement, and it changes nothing that a frame would keep, so these are not among the actions.  They only give
the steps names that mean the same everywhere.  How a body has to move for that is left to whoever does it.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame


@dataclass(kw_only=True, eq=False)
class Movement(Frame):
    """Something that is done as a step of an action."""

    target: Entity | None = None
    """What is moved, or what something is done to."""
    tool: Entity | None = None
    """What it is done with."""
    onto: Entity | None = None
    into: Entity | None = None
    over: Entity | None = None
    """What it is done above."""
    under: Entity | None = None
    along: Entity | None = None
    """What it moves along or through."""
    out_of: Entity | None = None
    beside: Entity | None = None


@dataclass(kw_only=True, eq=False)
class Holding(Movement):
    """Keeping something where it is, in the hand."""


@dataclass(kw_only=True, eq=False)
class TakingHold(Movement):
    """Closing the hand around something."""


@dataclass(kw_only=True, eq=False)
class LettingGo(Movement):
    """Opening the hand, so that what was in it stays where it is."""


@dataclass(kw_only=True, eq=False)
class LettingFall(LettingGo):
    """Opening the hand or turning it over, so that what was in it drops."""


@dataclass(kw_only=True, eq=False)
class Shifting(Movement):
    """Bringing something from one place to another."""


@dataclass(kw_only=True, eq=False)
class Lifting(Shifting):
    """Bringing something up, or out of something."""


@dataclass(kw_only=True, eq=False)
class SettingDown(Shifting):
    """Bringing something down until it rests on or in something."""


@dataclass(kw_only=True, eq=False)
class Dipping(Shifting):
    """Bringing something down into a substance."""


@dataclass(kw_only=True, eq=False)
class DrawingAlong(Shifting):
    """Moving something along or through something else while they touch."""


@dataclass(kw_only=True, eq=False)
class Rubbing(DrawingAlong):
    """Moving something to and fro on something else while pressing it against that."""


@dataclass(kw_only=True, eq=False)
class PushingAway(Shifting):
    """Moving something away with the hand against it."""


@dataclass(kw_only=True, eq=False)
class PullingCloser(Shifting):
    """Moving something towards oneself with the hand around it."""


@dataclass(kw_only=True, eq=False)
class MovingToAndFro(Shifting):
    """Moving something one way and back, several times."""


@dataclass(kw_only=True, eq=False)
class Circling(Shifting):
    """Moving something round and round."""


@dataclass(kw_only=True, eq=False)
class Tilting(Movement):
    """Leaning something over to one side."""


@dataclass(kw_only=True, eq=False)
class SettingUpright(Movement):
    """Bringing back what was tilted."""


@dataclass(kw_only=True, eq=False)
class Turning(Movement):
    """Rotating something."""


@dataclass(kw_only=True, eq=False)
class TurningOver(Turning):
    """Rotating something until its lower side is up."""


@dataclass(kw_only=True, eq=False)
class Pressing(Movement):
    """Pushing against something that gives way or stays where it is."""


@dataclass(kw_only=True, eq=False)
class Knocking(Movement):
    """Hitting something briefly against something else."""


@dataclass(kw_only=True, eq=False)
class PullingApart(Movement):
    """Separating what hangs together."""


@dataclass(kw_only=True, eq=False)
class PuttingTogether(Movement):
    """Joining things so that they make one."""


@dataclass(kw_only=True, eq=False)
class LayingOut(Movement):
    """Putting or spreading something so that all of it can be seen or reached."""


@dataclass(kw_only=True, eq=False)
class FoldingOver(Movement):
    """Bending something flat until it covers itself or something else."""


@dataclass(kw_only=True, eq=False)
class Wetting(Movement):
    """Getting something wet."""


@dataclass(kw_only=True, eq=False)
class LookingFor(Movement):
    """Finding out with one's eyes where something is, or how it is."""


@dataclass(kw_only=True, eq=False)
class Waiting(Movement):
    """Doing nothing while something happens by itself."""


MOVEMENTS: dict[str, type[Movement]] = {
    kind.__name__: kind
    for kind in (
        Movement, Holding, TakingHold, LettingGo, LettingFall, Shifting, Lifting, SettingDown, Dipping, DrawingAlong,
        Rubbing, PushingAway, PullingCloser, MovingToAndFro, Circling, Tilting, SettingUpright, Turning, TurningOver,
        Pressing, Knocking, PullingApart, PuttingTogether, LayingOut, FoldingOver, Wetting, LookingFor, Waiting,
    )
}  # fmt: skip
"""By name."""

OF_THE_HAND = tuple(kind.__name__ for kind in (Holding, TakingHold, LettingGo))
"""Those that only take something into the hand, keep it there or let it go, which follows from the frames before and after."""

PLACES = tuple(name for name in Movement.__annotations__ if name != "target")
"""The roles of a movement besides what is moved."""
