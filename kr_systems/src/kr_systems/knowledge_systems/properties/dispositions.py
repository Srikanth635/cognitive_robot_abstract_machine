"""
What a thing is disposed to, after Beßler et al., "A Formal Model of Affordances for Flexible Robotic Task Execution" (ECAI 2020).

* A **disposition** belongs to exactly one object, its bearer.  It can enable a task, whether that ever happens or not.
* It is realised when the bearer meets a **trigger**.
* An **affordance** describes a disposition.  It defines exactly one task, and the roles that the bearer and the trigger play in it.
* Two things **match** for a task if both have a disposition that affords it and each fits the role of the other's trigger.  What the
  agent is able to do is left out of that.

From the paper are these terms and the general classes :class:`Blockage`, :class:`Alteration`, :class:`Connectivity`,
:class:`Linkage`, :class:`Support`, :class:`Containment` and :class:`Insertion`.  Ours are the special ones below them, the rules that find
them from the other properties of a thing, the idea of a :class:`Hazard`, and the confidences.
"""

from __future__ import annotations

import operator
import typing
from collections.abc import Callable
from dataclasses import dataclass

from kr_systems import Happening

from kr_systems.knowledge_systems.properties.actions import Cutting, Navigating, PickingUp, Placing, Pouring, Wiping
from kr_systems.knowledge_systems.properties.property import DOES_NOT_APPLY, NOT_KNOWN, Origin
from kr_systems.knowledge_systems.properties.values import Care, Form, Matter, NotKnown, OpenAt

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.properties.actions import Action
    from kr_systems.knowledge_systems.properties.things import Thing


# Rules --------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Condition:
    """What one property has to be like for a disposition."""

    property: str
    compare: Callable[[typing.Any, typing.Any], bool]
    value: typing.Any
    words: str
    """The same for people, such as ``it is brittle``."""
    otherwise: str
    """What is said if it does not hold, such as ``it is not brittle``."""

    def holds_for(self, thing: Thing) -> bool | NotKnown:
        value = thing.properties[self.property].value
        if value is DOES_NOT_APPLY:
            return False
        return value if isinstance(value, NotKnown) else bool(self.compare(value, self.value))


def is_so(name: str, words: str, otherwise: str) -> Condition:
    return Condition(property=name, compare=operator.eq, value=True, words=words, otherwise=otherwise)


def is_not(name: str, words: str, otherwise: str) -> Condition:
    return Condition(property=name, compare=operator.eq, value=False, words=words, otherwise=otherwise)


def is_(name: str, value: typing.Any, words: str, otherwise: str) -> Condition:
    return Condition(property=name, compare=operator.eq, value=value, words=words, otherwise=otherwise)


def at_least(name: str, value: float, words: str, otherwise: str) -> Condition:
    return Condition(property=name, compare=operator.ge, value=value, words=words, otherwise=otherwise)


def one_of(name: str, values: tuple[typing.Any, ...], words: str, otherwise: str) -> Condition:
    return Condition(
        property=name, compare=lambda value, wanted: value in wanted, value=values, words=words, otherwise=otherwise
    )


SOLID = is_("matter", Matter.SOLID, "it is solid", "it is not solid")
MOVABLE = is_so("movable", "it can be carried", "it stays where it is")
HARD = is_so("hard", "it is hard", "it is not hard")
HOLLOW = is_so("hollow", "it is hollow", "it is not hollow")
OPEN_TOP = is_("opening", OpenAt.TOP, "it is open at the top", "it is not open at the top")


# The general classes ------------------------------------------------------------------------------


@dataclass(kw_only=True, eq=False, repr=False)
class Disposition:
    """Something that a thing would do, or allow, if."""

    trait: typing.ClassVar[str] = ""
    """The attribute of a thing that says whether it has this."""
    suits: typing.ClassVar[str] = ""
    """What is said of a thing that has it, after ``it is``.  Without it, that is the trait."""
    rests_on: typing.ClassVar[tuple[Condition, ...]] = ()
    """What a thing has to be like to have it.  All of these."""
    given: typing.ClassVar[str | None] = None
    """What has to be so besides when it is realised, for people."""
    hindered_by: typing.ClassVar[Condition | None] = None
    """What keeps it from being realised just now.  The thing has it all the same: a full mug can be filled again once it is empty."""

    or_else: typing.ClassVar[tuple[type[Disposition], ...]] = ()
    """What does just as well where this one is needed: things are put on a table, and into a drawer."""

    is_asked_for_by: typing.ClassVar[Happening | None] = None
    """What asks for it when it happens to a thing, whichever action it is in.  None if only its own task does."""

    affords: typing.ClassVar[type[Action] | None] = None
    bearer_role: typing.ClassVar[str] = ""
    trigger_role: typing.ClassVar[str] = ""

    is_hazard: typing.ClassVar[bool] = False

    bearer: Thing
    """What has it."""
    confidence: float
    because: str

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def is_assumed(self) -> bool:
        return self.bearer.properties[self.trait].is_assumed

    @property
    def affordance(self) -> Affordance | None:
        return Affordance(disposition=self) if self.affords else None

    @classmethod
    def judge(cls, thing: Thing) -> tuple[bool | NotKnown, float, str]:
        """Whether a thing has it, how sure that is, and why."""
        verdicts = [(condition, condition.holds_for(thing)) for condition in cls.rests_on]
        against = [each for each, holds in verdicts if holds is False]
        if against:
            closest = max(against, key=lambda each: thing.properties[each.property].confidence)
            found = thing.properties[closest.property]
            sure = found.confidence if found.is_known else 1.0
            return False, sure, f"{closest.otherwise}{_why(thing, closest.property)}"
        unknown = [each for each, holds in verdicts if isinstance(holds, NotKnown)]
        if unknown:
            return (
                NOT_KNOWN,
                0.0,
                f"nobody has said anything of {' and '.join(_open(thing, each.property) for each in unknown)}",
            )
        sure = 1.0
        for condition in cls.rests_on:
            sure *= thing.properties[condition.property].confidence
        return True, sure, ", ".join(f"{each.words}{_why(thing, each.property)}" for each in cls.rests_on)

    def __repr__(self) -> str:
        return f"{self.name}({self.bearer}, {self.confidence:.2f})"


def in_words(name: str) -> str:
    return name.replace("_", " ")


def _why(thing: Thing, name: str) -> str:
    """The reason for one property, unless that is no more than what is usual."""
    found = thing.properties[name]
    return "" if found.origin == Origin.ASSUMED or not found.is_known else f" ({found.because})"


def _open(thing: Thing, name: str) -> str:
    """A property that is not known, with the reason if it would follow from another one."""
    found = thing.properties[name]
    return f"{in_words(name)} ({found.because})" if found.rests_on else in_words(name)


class Blockage(Disposition):
    """To keep others from getting somewhere.  From the paper."""


class Alteration(Disposition):
    """To change others, or to undergo a change.  From the paper."""


class Connectivity(Disposition):
    """To have others connected to it.  From the paper."""


class Linkage(Connectivity):
    """Connectivity that holds against being pulled apart.  From the paper."""


class Support(Connectivity):
    """To keep others steady.  From the paper."""


class Containment(Disposition):
    """To hold others inside.  From the paper."""


class Insertion(Containment):
    """Containment with an opening to put things in through.  From the paper."""


# What enables an action -----------------------------------------------------------------------------


class Grasping(Linkage):
    """A hand can close around a part of it and lift it.  Whether a certain hand can is for the robot to say."""

    trait = "graspable"
    rests_on = (SOLID, MOVABLE)
    is_asked_for_by = Happening.LIFTED
    affords, bearer_role, trigger_role = PickingUp, "target", "hand"


class Standing(Support):
    """It stays where it is put down, on something that supports it."""

    trait = "placeable"
    rests_on = (SOLID, MOVABLE)
    is_asked_for_by = Happening.SET_DOWN
    affords, bearer_role, trigger_role = Placing, "target", "destination"


class Supporting(Support):
    """Things can be put on it."""

    trait = "supporting"
    rests_on = (SOLID, is_so("flat_top", "it has an even area on top", "it has no even area on top"))
    affords, bearer_role, trigger_role = Placing, "destination", "target"


class Filling(Insertion):
    """Something can be poured into it."""

    trait = "fillable"
    rests_on = (HOLLOW, OPEN_TOP)
    given = "it is not closed"
    hindered_by = is_so("full", "it is full already", "there is room in it")
    is_asked_for_by = Happening.FILLED
    affords, bearer_role, trigger_role = Pouring, "target", "substance"


Supporting.or_else = (Filling,)


class Emptying(Containment):
    """What is in it runs out when it is tilted."""

    trait = "emptiable"
    rests_on = (HOLLOW, OPEN_TOP, MOVABLE)
    given = "it is not closed, and there is something in it"
    hindered_by = is_("fill_level", 0, "there is nothing in it", "there is something in it")
    is_asked_for_by = Happening.EMPTIED
    affords, bearer_role, trigger_role = Pouring, "source", "substance"


class Flowing(Alteration):
    """It runs from one vessel into another."""

    trait = "pourable"
    rests_on = (one_of("matter", (Matter.LIQUID, Matter.POWDER), "it runs", "it does not run"),)
    affords, bearer_role, trigger_role = Pouring, "substance", "vessel"


class Dividing(Alteration):
    """It comes apart where a blade is drawn through it."""

    trait = "cuttable"
    rests_on = (
        SOLID,
        MOVABLE,
        is_so("penetrable", "a kitchen knife goes through it", "no kitchen knife goes through it"),
    )
    affords, bearer_role, trigger_role = Cutting, "target", "utensil"


class HavingABlade(Alteration):
    """It divides what it is drawn through."""

    trait, suits = "cutting", "fit to cut with"
    rests_on = (SOLID, MOVABLE, is_so("sharp", "it is sharp", "it is not sharp"))
    affords, bearer_role, trigger_role = Cutting, "tool", "target"


class LyingUnderneath(Support):
    """It holds what is cut, and keeps the blade from whatever is below."""

    trait, suits = "backing", "fit to lie under what is cut"
    rests_on = (
        SOLID,
        MOVABLE,
        HARD,
        is_so("flat_top", "it has an even area on top", "it has no even area on top"),
    )
    affords, bearer_role, trigger_role = Cutting, "base", "target"


class LettingItselfBeRubbed(Alteration):
    """Its surface holds against rubbing, and lets go of dirt."""

    trait = "wipeable"
    rests_on = (SOLID, HARD)
    affords, bearer_role, trigger_role = Wiping, "target", "tool"


class TakingUpDirt(Alteration):
    """It gives way to what it is rubbed on, and takes up what is wet or loose there."""

    trait, suits = "wiping", "fit to wipe with"
    rests_on = (
        SOLID,
        MOVABLE,
        is_so("absorbent", "it soaks up water", "it does not soak up water"),
        is_so("deformable", "it is soft", "it is not soft"),
        is_not("hollow", "it is not hollow", "it is hollow"),
        is_not("edible", "it is no food", "it is food"),
    )
    affords, bearer_role, trigger_role = Wiping, "tool", "target"


class BearingTraffic(Support):
    """One can walk or drive on it."""

    trait = "drivable"
    rests_on = (
        SOLID,
        is_so("ground_level", "it is even, wide and at the level of the ground", "it is not what one moves on"),
    )
    affords, bearer_role, trigger_role = Navigating, "ground", "agent"


class StandingInTheWay(Blockage):
    """Nobody gets through where it is, so one has to go around it."""

    trait = "blocking"
    rests_on = (
        SOLID,
        is_not("movable", "it stays where it is", "it can be carried away"),
        is_not("ground_level", "it is not the ground", "it is the ground"),
    )
    affords, bearer_role, trigger_role = Navigating, "obstacle", "agent"


# What can go wrong -----------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """What is so after a hazard was brought out."""

    property: str
    value: typing.Any


@dataclass(kw_only=True, eq=False, repr=False)
class Hazard(Alteration):
    """
    A disposition that nobody wants to be realised.  In the terms of the paper it is an alteration that the bearer undergoes.  That it is
    set apart, and that it says what to be careful about, is ours.  It enables no task, so there is no affordance for it.
    """

    is_hazard: typing.ClassVar[bool] = True
    brought_out_by: typing.ClassVar[frozenset[Happening]] = frozenset()
    """What has to happen to its bearer for that, whichever action it happens in."""
    trigger: typing.ClassVar[str] = ""
    """What it takes, for people."""
    then: typing.ClassVar[str] = ""
    """What happens, for people."""
    care: typing.ClassVar[tuple[Care, ...]] = ()
    """What a careful person does so that it does not happen."""
    needs_a_state: typing.ClassVar[bool] = False
    """Whether it takes a state that the bearer is in at times only, such as being hot.  If nobody has seen it, the danger may not be there."""

    @property
    def is_unseen(self) -> bool:
        """Whether nobody knows if the bearer is in the state that it takes."""
        return self.needs_a_state and isinstance(self.can_be_realised(), NotKnown)

    def can_be_realised(self) -> bool | NotKnown:
        """Whether what is given holds, as far as the world says anything about that."""
        return NOT_KNOWN

    def care_for(self) -> tuple[Care, ...]:
        return self.care


class Breaking(Hazard):
    """It breaks when it falls or is knocked."""

    trait = "fragile"
    rests_on = (SOLID, MOVABLE, is_so("brittle", "it is brittle", "it is not brittle"))
    given = "it lands on something hard"
    brought_out_by = frozenset({Happening.HELD, Happening.LIFTED, Happening.SET_DOWN, Happening.LET_GO, Happening.PRESSED})
    trigger, then = "it falls or is knocked against something hard", "it breaks"
    care = (Care.GENTLY, Care.AWAY_FROM_THE_EDGE)


class Spilling(Hazard):
    """What is in it runs over when it is tilted or jerked."""

    trait = "spillable"
    rests_on = (HOLLOW, OPEN_TOP, MOVABLE)
    given = "it is not closed, and there is something in it"
    brought_out_by = frozenset({Happening.HELD, Happening.LIFTED, Happening.SET_DOWN})
    trigger, then = "it is tilted or jerked", "what is in it is spilled"
    care = (Care.UPRIGHT, Care.SLOWLY)
    needs_a_state = True

    def can_be_realised(self) -> bool | NotKnown:
        level = self.bearer.fill_level
        return level if isinstance(level, NotKnown) else level > 0


class Crushing(Hazard):
    """It is dented or bruised when it is held too tightly."""

    trait = "crushable"
    rests_on = (SOLID, MOVABLE, is_so("deformable", "it gives way when pressed", "it does not give way when pressed"))
    brought_out_by = frozenset({Happening.TAKEN, Happening.PRESSED})
    trigger, then = "it is held too tightly", "it is dented or bruised"
    care = (Care.GENTLY,)


class RollingAway(Hazard):
    """It does not stay where it is put."""

    trait = "rollable"
    rests_on = (
        SOLID,
        MOVABLE,
        is_("form", Form.BALL, "it is round", "it is not round"),
        is_not("flat_bottom", "nothing on it is flat", "it has a flat side"),
    )
    given = "nothing holds it, such as the rim of a bowl"
    brought_out_by = frozenset({Happening.LET_GO, Happening.PRESSED})
    trigger, then = "it is let go on something flat", "it rolls away"
    care = (Care.WHERE_IT_CANNOT_ROLL, Care.AWAY_FROM_THE_EDGE)


class ToppingOver(Hazard):
    """It falls over when it is knocked, or put down at an angle."""

    trait = "tippable"
    rests_on = (
        SOLID,
        MOVABLE,
        at_least("slenderness", 2.0, "it is at least twice as high as wide", "it is not twice as high as wide"),
    )
    brought_out_by = frozenset({Happening.SET_DOWN, Happening.PRESSED, Happening.RUBBED})
    trigger, then = "it is knocked, or let go before it stands", "it falls over"
    care = (Care.UPRIGHT, Care.ONLY_LET_GO_WHEN_IT_STANDS)


class GettingHot(Hazard):
    """It gets as hot as what is in it or on what it stood."""

    trait = "heatable"
    rests_on = (SOLID, MOVABLE, is_so("conductive", "it conducts heat", "it does not conduct heat well"))
    given = "it stood on a stove, or something hot is in it"
    brought_out_by = frozenset({Happening.TAKEN, Happening.HELD})
    trigger, then = "it is touched while hot", "whoever touches it is burned"
    care = (Care.BY_THE_HANDLE,)
    needs_a_state = True

    def care_for(self) -> tuple[Care, ...]:
        return self.care if self.bearer.has_handle == True else ()


class Wounding(Hazard):
    """It cuts or pricks whoever gets to where it is sharp."""

    trait = "wounding"
    rests_on = (SOLID, MOVABLE, is_so("sharp", "it is sharp", "it is not sharp"))
    brought_out_by = frozenset({Happening.TAKEN, Happening.HELD})
    trigger, then = "a hand or a person gets to where it is sharp", "they are hurt"
    care = (Care.BY_THE_HANDLE, Care.AWAY_FROM_PEOPLE)

    def care_for(self) -> tuple[Care, ...]:
        return self.care if self.bearer.has_handle == True else self.care[1:]


class Soaking(Hazard):
    """Water gets into it and leaves a stain, or makes it swell."""

    trait = "soakable"
    rests_on = (SOLID, HARD, is_so("absorbent", "it soaks up water", "it does not soak up water"))
    brought_out_by = frozenset({Happening.RUBBED})
    trigger, then = "it gets wet and stays so", "it swells or keeps a stain"
    care = (Care.WITH_LITTLE_WATER,)


ENABLING: tuple[type[Disposition], ...] = (
    Grasping, Standing, Supporting, Filling, Emptying, Flowing, Dividing, HavingABlade, LyingUnderneath, LettingItselfBeRubbed, TakingUpDirt,
    BearingTraffic, StandingInTheWay,
)  # fmt: skip
HAZARDS: tuple[type[Hazard], ...] = (
    Breaking, Spilling, Crushing, RollingAway, ToppingOver, GettingHot, Wounding, Soaking,
)  # fmt: skip
DISPOSITIONS: tuple[type[Disposition], ...] = (*ENABLING, *HAZARDS)
"""All that are looked for in a thing.  To add one, write a class, put it here, and give :class:`~kr_systems.knowledge_systems.properties.things.Thing` its trait."""


# Affordances ----------------------------------------------------------------------------------------

SPECIAL_ROLES = {
    (Pouring, "source"): "vessel", (Pouring, "target"): "vessel", (Cutting, "tool"): "utensil", (Cutting, "base"): "utensil",
}  # fmt: skip
"""
Roles that are a special case of a more general one.  What is poured flows between vessels, whichever of the two each is, and what is cut has a
utensil above and one below.
"""


@dataclass(kw_only=True, eq=False, repr=False)
class Affordance:
    """
    Describes one disposition: the one task that it enables, and the roles that the bearer and the trigger play in that.
    """

    disposition: Disposition

    @property
    def bearer(self) -> Thing:
        return self.disposition.bearer

    @property
    def action(self) -> type[Action]:
        """The task."""
        return self.disposition.affords

    @property
    def task(self) -> str:
        """The name of the task."""
        return self.action.__name__

    @property
    def bearer_role(self) -> str:
        return self.disposition.bearer_role

    @property
    def trigger_role(self) -> str:
        return self.disposition.trigger_role

    @property
    def confidence(self) -> float:
        return self.disposition.confidence

    @property
    def because(self) -> str:
        return self.disposition.because

    def matches(self, other: Affordance) -> bool:
        """The dispositional match of the paper: both afford the same task, and each fits the role of the other's trigger."""
        return (
            self.bearer is not other.bearer
            and self.action is other.action
            and _fits(self.action, self.bearer_role, other.trigger_role)
            and _fits(self.action, other.bearer_role, self.trigger_role)
        )

    def __repr__(self) -> str:
        return f"{self.bearer} affords {self.task} as the {self.bearer_role} ({self.confidence:.2f})"


def _fits(action: type[Action], role: str, wanted: str) -> bool:
    return role == wanted or SPECIAL_ROLES.get((action, role)) == wanted
