"""
Classes a query is resolved against in the resolver's tests, each named for the pattern
of slots it exercises. They import only krrood, as a caller's own classes would.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from krrood.entity_query_language.predicate import Symbol
from krrood.patterns.mixin import ParameterMixin


# %% individuals and kinds chosen among candidates
@dataclass(eq=False)
class CandidateBody(Symbol):
    """
    A body an action may be given, chosen among the bodies that exist.
    """

    name: str
    """
    The name identifying the body.
    """


@dataclass(eq=False)
class Container(Symbol):
    """
    Something that holds what is put into it.
    """


@dataclass(eq=False)
class Cup(Container):
    """
    A small container to drink from.
    """


@dataclass(eq=False)
class Bowl(Container):
    """
    A wide, shallow container.
    """


# %% an individual and a value
@dataclass(eq=False)
class ActionWithBodyAndValueSlots(Symbol):
    """
    Tilt one body to pour from it.
    """

    source: CandidateBody
    """
    The body poured from.
    """

    angle: float = 0.5
    """
    The angle to tilt the body to, in radians.
    """


# %% defaults, enumerations and slots that may stay empty
class Side(Enum):
    """
    Which side of a body an action works on.
    """

    LEFT = 1
    RIGHT = 2


@dataclass(eq=False)
class ActionWithADefaultChoice(Symbol):
    """
    Work on one side of a body, a side being conventional.
    """

    source: CandidateBody
    """
    The body worked on.
    """

    side: Side = Side.RIGHT
    """
    The side of the body worked on.
    """

    depth: float | None = None
    """
    How deep to work into the body, in meters; nothing for the action's own choice.
    """

    support: CandidateBody | None = None
    """
    The body to rest the worked body on; nothing when it needs no support.
    """


# %% a kind, and a value of one of several types
@dataclass(eq=False)
class ActionOnAKindOfContainer(Symbol):
    """
    Fetch a container of some kind, any individual of that kind doing.
    """

    container_kind: type[Container]
    """
    The kind of container to fetch.
    """


@dataclass(eq=False)
class ActionWithAValueOfSeveralTypes(Symbol):
    """
    Pour an amount given as a count of portions or as a word for it.
    """

    amount: int | str
    """
    How much to pour: a number of portions, or a word such as "half".
    """


# %% source shown with the classes a type specialises
@dataclass(eq=False)
class ActionPlannedByItsParent(Symbol):
    """
    An action whose plan its specialisations inherit.
    """

    source: CandidateBody
    """
    The body acted on.
    """

    def plan(self) -> str:
        """
        :return: What the action does with its body.
        """
        return f"grasp {self.source.name}"


@dataclass(eq=False)
class ActionInheritingItsPlan(ActionPlannedByItsParent):
    """
    An action declaring nothing but what it inherits.
    """


# %% field docstrings in paragraphs and from a mixin
@dataclass(eq=False)
class LimitsSpeed:
    """
    Something whose motion can be limited in speed.
    """

    speed_limit: float | None = None
    """
    The fastest the effector may move, in metres per second.

    ``None`` leaves it to the controller.
    """


@dataclass(eq=False)
class ActionDocumentedInParagraphs(Symbol, LimitsSpeed):
    """
    Pour from a held vessel, tilting it next to the rim it pours over.
    """

    tilt: float = 1.85
    """
    How far the vessel is tilted, in radians.

    Measured from upright.
    """


# %% a parameter added by a parameter mixin
@dataclass(eq=False, kw_only=True)
class HasClearanceParameter(ParameterMixin):
    """
    Adds the clearance an action keeps from what it approaches.
    """

    clearance: float = 0.1
    """
    How far the effector stays from what it approaches, in metres.
    """


@dataclass(eq=False, kw_only=True)
class ActionWithAParameterFromAMixin(Symbol, LimitsSpeed, HasClearanceParameter):
    """
    Pour from a held vessel, keeping clear of the rim it pours over.
    """

    tilt: float = 1.85
    """
    How far the vessel is tilted, in radians.
    """


# %% a value of a structure of its own
@dataclass(eq=False, kw_only=True)
class Place:
    """
    A place on the floor, as a structure of its own rather than an individual.
    """

    x: float
    """
    How far along the floor's x axis the place is, in metres.
    """

    y: float
    """
    How far along the floor's y axis the place is, in metres.
    """


@dataclass(eq=False, kw_only=True)
class ActionToAPlace(Symbol):
    """
    Go to a place.
    """

    destination: Place
    """
    Where to go.
    """

    speed: float = 0.5
    """
    How fast to go, in metres per second.
    """


@dataclass(eq=False, kw_only=True)
class ActionPassingAPlace(Symbol):
    """
    Go to a place, passing another on the way when one is given.
    """

    destination: Place
    """
    Where to go.
    """

    waypoint: Place | None = None
    """
    Where to pass on the way, or nowhere in particular.
    """


# %% a slot inside a nested description
@dataclass(eq=False)
class Grip(Symbol):
    """
    How a hand holds something.
    """

    force: float = 5.0
    """
    How hard the hand closes, in newtons.
    """


@dataclass(eq=False)
class ActionWithANestedDescription(Symbol):
    """
    Hold something with a grip.
    """

    grip: Grip
    """
    The grip the hand takes, which decides how firmly the thing is held.
    """


# %% a nested description whose values are checked together
@dataclass(eq=False, kw_only=True)
class HoldOnABody(Symbol):
    """
    How firmly a hand holds one body.
    """

    body: CandidateBody
    """
    The body held.
    """

    force: float
    """
    How hard the hand closes on the body, in newtons.
    """


@dataclass(eq=False, kw_only=True)
class ActionHoldingABody(Symbol):
    """
    Hold a body.
    """

    hold: HoldOnABody
    """
    Which body is held and how firmly.
    """
