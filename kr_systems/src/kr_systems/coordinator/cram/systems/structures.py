"""
What each of the five systems says, in the structure that this system has for it, and
with roles in the place of the things. Classes and fields are called as they are in the
system, so that a query can go from what is kept to the system itself:
``known.what.name == phase.name``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from kr_systems.knowledge_systems.properties.values import Quantity
from typing_extensions import TYPE_CHECKING, ClassVar, Mapping, Self

from kr_systems.coordinator import Amount, Structure, in_order

if TYPE_CHECKING:
    from kr_systems.knowledge_systems.causal.causal_model import Mechanism
    from kr_systems.knowledge_systems.image_schemas.events import Scene
    from kr_systems.knowledge_systems.properties.advice import Advice
    from kr_systems.knowledge_systems.properties.dispositions import Hazard
    from kr_systems.knowledge_systems.sensorimotor.phases import Condition, Phase


# %% frames


@dataclass(frozen=True, kw_only=True)
class SlotFiller(Structure):
    """
    Who usually fills a slot of a frame, or part of an action.
    """

    frame: str
    """
    The name of the frame.
    """

    slot: str
    """
    The name of the slot.
    """

    filler: str
    """
    The sort of thing.
    """

    fit: str
    """
    Whether it is usual, stands in for something usual, or is only possible.
    """

    rank: int
    """
    0 for the most usual.
    """

    has: tuple[str, ...] = ()
    """
    What is built into the same piece of furniture, such as an oven.
    """


# %% properties


@dataclass(frozen=True, kw_only=True)
class DispositionOf(Structure):
    """
    Something that a thing would do, or that keeps it from playing its part, such as
    being fragile.
    """

    is_about_a_thing: ClassVar[bool] = True
    """
    It says what the thing is like.
    """

    role: str
    """
    The role that the thing has in the action.
    """

    trait: str
    """
    The name of the disposition.
    """

    about: str
    """
    Whether it needs care or does not suit.
    """

    care: tuple[str, ...] = ()
    """
    What prevents it, in the words that the system has for that.
    """

    for_want_of: tuple[str, ...] = ()
    """
    If it does not suit: the properties that would have to be otherwise.
    """

    @property
    def trait_of_a_thing(self) -> DispositionOf:
        """
        The disposition, without what is done about it.
        """
        return dataclasses.replace(self, care=(), for_want_of=())

    @classmethod
    def from_advice(cls, *, advice: Advice) -> Self:
        """
        :return: The disposition that a piece of advice rests on.
        """
        return cls(
            role=advice.role,
            trait=advice.trait,
            about=str(advice.about),
            care=tuple(map(str, advice.care)),
            for_want_of=cls._missing_properties(advice=advice),
        )

    @staticmethod
    def _missing_properties(*, advice: Advice) -> tuple[str, ...]:
        """
        Something that is full cannot be filled, and neither can a plate, but these are
        two different reasons.

        :return: The properties that keep the thing from playing its part.
        """
        if str(advice.about) == "care":
            return ()
        needed = next(
            (
                each.disposition
                for each in advice.action.needs
                if each.trait == advice.trait and each.role == advice.role
            ),
            None,
        )
        if needed is None:
            return ()
        if advice.thing.details(advice.trait).value is True:
            hindered_by = needed.hindered_by
            return () if hindered_by is None else (hindered_by.property,)
        return tuple(
            each.property
            for each in needed.rests_on
            if each.holds_for(advice.thing) is not True
        )


@dataclass(frozen=True, kw_only=True)
class QuantityOf(Structure):
    """
    How much of a property something has.
    """

    is_about_a_thing: ClassVar[bool] = True
    """
    It says what the thing is like.
    """

    role: str
    """
    The role that the thing has in the action.
    """

    property: str
    """
    The name of the property.
    """

    amount: Amount
    """
    How much it is.
    """

    @classmethod
    def from_advice(cls, *, advice: Advice) -> Self | None:
        """
        The advice does not say which property it is about, only how much it is and why.

        :return: The quantity that is good to know beforehand, if it can be told.
        """
        for name in advice.thing.properties:
            found = advice.thing.details(name)
            if (
                found.is_known
                and isinstance(found.value, Quantity)
                and found.because == advice.because
                and str(found.value) in advice.words
            ):
                amount = Amount(value=float(found.value), unit=str(found.value.unit))
                return cls(role=advice.role, property=name, amount=amount)
        return None


def advice_structure(advice: Advice) -> Structure | None:
    """
    :return: A piece of advice as an object; none if it cannot be told what it is about.
    """
    if str(advice.about) == "measure":
        return QuantityOf.from_advice(advice=advice)
    return DispositionOf.from_advice(advice=advice)


@dataclass(frozen=True, kw_only=True)
class HazardAround(Structure):
    """
    That something stands around that could do something nobody wants.
    """

    hazard: str
    """
    The class of the hazard.
    """

    trait: str
    """
    What such a thing is called, such as fragile.
    """

    @classmethod
    def from_hazard(cls, *, hazard: Hazard) -> Self:
        """
        :return: The hazard, without the thing that it is about.
        """
        return cls(hazard=type(hazard).__name__, trait=hazard.trait)


# %% sensorimotor phases


@dataclass(frozen=True, kw_only=True)
class ConditionOf(Structure):
    """
    Something that is so at the end of a phase.
    """

    first: str
    """
    The role of what it is about.
    """

    relation: str
    """
    How the two are related.
    """

    second: str | None = None
    """
    The role of the other thing, or the state that the first one is in.
    """

    @classmethod
    def from_condition(cls, *, condition: Condition) -> Self:
        """
        :return: The condition, with roles in the place of the things.
        """
        first, second = condition.roles
        return cls(
            first=str(first),
            relation=str(condition.relation),
            second=condition.words or None if second is None else str(second),
        )


@dataclass(frozen=True, kw_only=True)
class CorrectionOf(Structure):
    """
    What a difference from the prediction means.
    """

    outcome: str
    """
    How the prediction came out.
    """

    updates: str | None = None
    """
    The property that is remembered otherwise from then on.
    """


@dataclass(frozen=True, kw_only=True)
class PhaseOf(Structure):
    """
    One part of a movement, up to the contact or other event that ends it.
    """

    action: str
    """
    The name of the action.
    """

    name: str
    """
    What the phase is called.
    """

    number: int
    """
    Its place among the phases of the action.
    """

    moves: str
    """
    The role of what moves.
    """

    way: str
    """
    Where it moves.
    """

    ends_with: str
    """
    The sort of event.
    """

    subgoal: ConditionOf
    """
    What is so at its end.
    """

    if_missing: CorrectionOf | None = None
    """
    What it means if the event does not come.
    """

    @classmethod
    def from_phase(cls, *, phase: Phase, action: str, roles: Mapping[str, str]) -> Self:
        """
        :param action: The name of the action.
        :param roles: By the name that somebody has in the phase, its role.
        :return: The phase, with roles in the place of the things.
        """
        moves, missing = str(phase.motion.moves), phase.if_missing
        correction = None
        if missing:
            correction = CorrectionOf(
                outcome=str(missing.outcome), updates=missing.updates or None
            )
        return cls(
            action=action,
            name=phase.name,
            number=phase.number,
            moves=roles.get(moves, moves),
            way=str(phase.motion.way),
            ends_with=type(phase.ends_with).__name__,
            subgoal=ConditionOf.from_condition(condition=phase.subgoal),
            if_missing=correction,
        )


# %% image schemas


@dataclass(frozen=True, kw_only=True)
class SchemaOf(Structure):
    """
    One image schema between two roles.
    """

    schema: str
    """
    The class of the schema.
    """

    locatum: str
    """
    The role of what is somewhere.
    """

    relatum: str | None = None
    """
    The role of what that is told by.
    """


@dataclass(frozen=True, kw_only=True)
class SceneOf(Structure):
    """
    The image schemas that hold together at one time.
    """

    action: str
    """
    The name of the action.
    """

    number: int
    """
    Its place among the scenes of the action.
    """

    schemas: tuple[SchemaOf, ...]
    """
    What holds in it.
    """

    @classmethod
    def from_scene(cls, *, scene: Scene, action: str, roles: Mapping[str, str]) -> Self:
        """
        :param action: The name of the action.
        :param roles: By the name that somebody has in the scene, its role.
        :return: The scene, with roles in the place of the things.
        """
        schemas = []
        for each in scene.schemas:
            named = [roles.get(name, name) for name in each.named]
            taking_part = dict(zip(("locatum", "relatum"), named, strict=True))
            schemas.append(SchemaOf(schema=type(each).__name__, **taking_part))
        return cls(action=action, number=scene.number, schemas=in_order(schemas))


# %% causes


@dataclass(frozen=True, kw_only=True)
class VariableIs(Structure):
    """
    That a variable has one of some values.
    """

    variable: str
    """
    The name of the variable.
    """

    values: tuple[str, ...]
    """
    The values that it can have.
    """


@dataclass(frozen=True, kw_only=True)
class RuleOf(Structure):
    """
    If all of these are so, the effect has that value.
    """

    when: tuple[VariableIs, ...]
    """
    What has to be so.
    """

    then: str
    """
    The value of the effect.
    """


@dataclass(frozen=True, kw_only=True)
class MechanismOf(Structure):
    """
    How one variable follows from its direct causes.
    """

    action: str
    """
    The name of the action.
    """

    effect: str
    """
    The name of the variable that follows.
    """

    wanted: tuple[str, ...]
    """
    The values of the effect that are a success. Empty if it is no outcome.
    """

    rules: tuple[RuleOf, ...]
    """
    The first that applies decides.
    """

    otherwise: str
    """
    The value of the effect if none of the rules applies.
    """

    @classmethod
    def from_mechanism(cls, *, mechanism: Mechanism, action: str) -> Self:
        """
        :param action: The name of the action.
        :return: The mechanism as an object that can be kept.
        """
        rules = []
        for rule in mechanism.rules:
            causes = rule.when.items()
            when = [VariableIs(variable=name, values=(*some,)) for name, some in causes]
            rules.append(RuleOf(when=tuple(when), then=rule.then))
        return cls(
            action=action,
            effect=mechanism.effect.name,
            wanted=tuple(mechanism.effect.wanted),
            rules=tuple(rules),
            otherwise=mechanism.otherwise,
        )


@dataclass(frozen=True, kw_only=True)
class ShownVariable(Structure):
    """
    What a result that can be looked up says about a variable.
    """

    result: Structure
    """
    What was looked up.
    """

    is_so: bool
    """
    Whether it is about the case that the result holds, or that it does not.
    """

    variable: str
    """
    The name of the variable.
    """

    value: str
    """
    The value that the variable had then.
    """


# %% what the world says of an option


@dataclass(frozen=True, kw_only=True)
class HasRoom(Structure):
    """
    Whether something fits there, and what is in the way.
    """

    behind: str | None = None
    """
    The sort of what is shut before it.
    """


@dataclass(frozen=True, kw_only=True)
class IsOpen(Structure):
    """
    Whether somebody could look into it.
    """


@dataclass(frozen=True, kw_only=True)
class IsAtHand(Structure):
    """
    Whether it stands free.
    """


@dataclass(frozen=True, kw_only=True)
class CanTakeMore(Structure):
    """
    Whether something more goes into it.
    """

    fill_level: Amount | None = None
    """
    How full it is. None if nobody has measured it.
    """


# %% what the world says of a way of holding something


@dataclass(frozen=True, kw_only=True)
class FitsBetweenTheFingers(Structure):
    """
    Whether a hand opens wide enough to hold it there.
    """

    width: Amount | None = None
    """
    How wide it is between the fingers. None if nobody can tell.
    """


@dataclass(frozen=True, kw_only=True)
class IsWithinReach(Structure):
    """
    Whether the joints of an arm allow it from any place to stand.
    """


@dataclass(frozen=True, kw_only=True)
class HasRoomForTheHand(Structure):
    """
    Whether the open hand gets there without running into something.
    """


@dataclass(frozen=True, kw_only=True)
class FingerInTheContents(Structure):
    """
    Whether a finger is in what is in the thing if it is held there.
    """

    is_so: bool | None
    """
    None if nobody has measured how full it is.
    """


@dataclass(frozen=True, kw_only=True)
class HandOverTheOpening(Structure):
    """
    Whether the hand is over the opening of the thing if it is held there.
    """

    is_so: bool
    """
    Whether it is over more than a little of it.
    """


# %% what the world says to a question that a model has picked


@dataclass(frozen=True, kw_only=True)
class SortsOfThings(Structure):
    """
    Which sorts of things were found, such as what stands on something.
    """

    kinds: tuple[str, ...] = ()
    """
    Their classes. Empty if there is nothing.
    """


@dataclass(frozen=True, kw_only=True)
class SeveralAmounts(Structure):
    """
    Several numbers that belong together, such as width, depth and height.
    """

    amounts: tuple[Amount, ...]
    """
    The numbers, in a fixed order.
    """


@dataclass(frozen=True, kw_only=True)
class YesOrNoIs(Structure):
    """
    That something is so, or is not.
    """

    is_so: bool
    """
    Whether it is so.
    """


@dataclass(frozen=True, kw_only=True)
class NotedValue(Structure):
    """
    Something that somebody noted of a thing.
    """

    name: str
    """
    What was noted, such as ``material``.
    """

    value: str | float | bool
    """
    What it is.
    """


@dataclass(frozen=True, kw_only=True)
class Notes(Structure):
    """
    Everything that somebody noted of a thing.
    """

    values: tuple[NotedValue, ...]
    """
    What was noted, by name.
    """
