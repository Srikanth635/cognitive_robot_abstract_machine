"""
The questions to the world that the coordinator's model can pick from if it would have
to know something to choose.

It picks one and what it is about, and writes nothing itself. The world agent answers
with the predicate that every system uses for it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields

from kr_systems import NOT_KNOWN, FactSource, WorldFact
from krrood.entity_query_language.factories import entity, variable
from krrood.patterns.classproperty import classproperty
from kr_systems.cram_interface.things import (
    Handle,
    HasDoors,
    HasFillLevel,
    HasMovableJoint,
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
    Room,
    ShelfLayer,
)
from kr_systems.cram_interface.robots import AbstractRobot
from typing_extensions import Any, Mapping
from kr_systems.world.world_agent import (
    BoxAround,
    CarrierOf,
    DoorsOf,
    FillLevelOf,
    HeightOfTopOf,
    IsVisible,
    IsShutAway,
    IsUpright,
    NamesNotedOf,
    NotedOf,
    OpeningOf,
    RoomInside,
    RoomOf,
    StandsOn,
    WorldAgent,
)

from kr_systems.coordinator import Amount, Fact, Grade, Structure, WorldQuestion
from kr_systems.coordinator.cram.systems.structures import (
    NotedValue,
    Notes,
    SeveralAmounts,
    SortsOfThings,
    YesOrNoIs,
)


# %% what all of them have in common


def can_be_moved(*, thing: Any) -> bool:
    """
    In CRAM, a door and a drawer can be grasped as well.

    :return: Whether something can be taken away as a whole, and is no part of
        furniture.
    """
    return isinstance(thing, IsGraspable) and not isinstance(
        thing, Handle | HasMovableJoint
    )


@dataclass(eq=False, kw_only=True)
class KnownQuestion(ABC):
    """
    One question to the world agent, with how its answer is put into words.
    """

    world: WorldAgent
    """
    Whoever answers.
    """

    @classproperty
    @abstractmethod
    def name(cls) -> str:
        """
        The question in a few words.
        """

    @classproperty
    @abstractmethod
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """

    @classmethod
    def all_kinds(cls) -> list[type[KnownQuestion]]:
        """
        :return: Everything that can be picked, in the order in which it is shown.
        """
        return cls.__subclasses__()

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return True

    @abstractmethod
    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        """
        :param name: What the thing is called in the step.
        :return: What the world says.
        """

    def ask(self, *, question: Any) -> WorldFact:
        """
        :return: What the world agent answers.
        """
        return self.world.ask(question, asked_by="coordinator")

    def tell(
        self,
        *,
        words: str,
        what: Structure,
        source: FactSource = FactSource.MEASURED,
    ) -> Fact:
        """
        :param words: The answer in a sentence that also says what was asked.
        :param what: The answer as an object, without the name of any thing.
        :return: An answer that somebody knows.
        """
        is_noted = source is FactSource.NOTED
        grade = Grade.NOTED if is_noted else Grade.MEASURED
        return Fact(words=words, grade=grade, what=what)

    @staticmethod
    def tell_not_known(*, words: str) -> Fact:
        """
        :return: That nobody knows it, which never means no.
        """
        return Fact(words=words, holds=NOT_KNOWN, grade=Grade.NOT_SEEN)


# %% what is in it


@dataclass(eq=False, kw_only=True)
class HowFull(KnownQuestion):
    """
    How full something is.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "how full it is"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return FillLevelOf

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return isinstance(thing, HasFillLevel) or can_be_moved(thing=thing)

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        found = self.ask(question=FillLevelOf(thing=thing))
        if found.holds is NOT_KNOWN:
            return self.tell_not_known(words=f"nobody has measured how full {name} is")
        return self.tell(
            words=f"{name} is {found.holds:.0%} full",
            what=Amount(value=found.holds),
            source=found.source,
        )


@dataclass(eq=False, kw_only=True)
class HowMuchGoesIn(KnownQuestion):
    """
    How much goes into something.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "how much goes into it"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return RoomInside

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return isinstance(thing, HasFillLevel) or can_be_moved(thing=thing)

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        found = self.ask(question=RoomInside(thing=thing)).holds
        if found is NOT_KNOWN:
            return self.tell_not_known(
                words=f"nobody has measured how much goes into {name}"
            )
        milliliters = found * 1e6
        return self.tell(
            words=f"{milliliters:.0f} ml go into {name}",
            what=Amount(value=milliliters, unit="ml"),
        )


# %% its size


@dataclass(eq=False, kw_only=True)
class HowLarge(KnownQuestion):
    """
    How large something is.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "how large it is"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return BoxAround

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        box = self.ask(question=BoxAround(thing=thing)).holds
        if box is NOT_KNOWN:
            return self.tell_not_known(words=f"nobody knows how large {name} is")
        sizes = [float(each) * 100 for each in box.size]
        written = " x ".join(f"{each:.0f}" for each in sizes)
        amounts = tuple(Amount(value=each, unit="cm") for each in sizes)
        return self.tell(
            words=f"{name} is {written} cm large, the last being its height",
            what=SeveralAmounts(amounts=amounts),
        )


@dataclass(eq=False, kw_only=True)
class HowHighItReaches(KnownQuestion):
    """
    How high the top of something is.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "how high its top is above the floor"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return HeightOfTopOf

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        height = self.ask(question=HeightOfTopOf(thing=thing)).holds
        if height is NOT_KNOWN:
            return self.tell_not_known(
                words=f"nobody knows how high the top of {name} is"
            )
        return self.tell(
            words=f"the top of {name} is {height:.2f} m above the floor",
            what=Amount(value=height, unit="m"),
        )


# %% where it is, and what is there


@dataclass(eq=False, kw_only=True)
class WhatStandsOnIt(KnownQuestion):
    """
    What stands on or in a piece of furniture.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "what stands on it or in it"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return StandsOn

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return isinstance(thing, HasSupportingSurface)

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        """
        :return: What the world has there. That there is nothing behind a shut door only
            says that nobody has looked.
        """
        twin = self.world.world
        graspable = [
            each for each in twin.semantic_annotations if can_be_moved(thing=each)
        ]
        other = variable(IsGraspable, domain=graspable)
        stands = StandsOn(thing=other, furniture=thing)
        found = {
            each.root.name.name: type(each).__name__
            for each in self.ask(question=entity(other).where(stands)).holds
        }
        if not found and self.ask(question=IsShutAway(furniture=thing)).holds:
            return self.tell_not_known(
                words=f"nobody has seen what is in {name}, since it is shut"
            )
        names = ", ".join(sorted(found)) or "nothing that is known"
        kinds = tuple(sorted({*found.values()}))
        return self.tell(
            words=f"on or in {name} there is {names}", what=SortsOfThings(kinds=kinds)
        )


@dataclass(eq=False, kw_only=True)
class WhatItStandsOn(KnownQuestion):
    """
    What something stands on.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "what it stands on or in"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return CarrierOf

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return can_be_moved(thing=thing)

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        surfaces = [
            each
            for each in self.world.world.semantic_annotations
            if isinstance(each, HasSupportingSurface) and each.root is not thing.root
        ]
        carrier = self.ask(question=CarrierOf(thing=thing, among=surfaces)).holds
        if carrier is None:
            return self.tell(
                words=f"{name} stands on nothing that is known", what=SortsOfThings()
            )
        return self.tell(
            words=f"{name} stands on or in {carrier.root.name.name}",
            what=SortsOfThings(kinds=(type(carrier).__name__,)),
        )


@dataclass(eq=False, kw_only=True)
class WhichRoom(KnownQuestion):
    """
    Which room something is in.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "which room it is in"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return RoomOf

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether the world has any rooms.
        """
        return any(
            isinstance(each, Room) for each in self.world.world.semantic_annotations
        )

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        room = self.ask(question=RoomOf(thing=thing)).holds
        if room is NOT_KNOWN:
            return self.tell_not_known(words=f"nobody knows which room {name} is in")
        kind = type(room).__name__
        return self.tell(
            words=f"{name} is in {room.name.name}, a {kind}",
            what=SortsOfThings(kinds=(kind,)),
        )


# %% how it is


@dataclass(eq=False, kw_only=True)
class HowFarOpen(KnownQuestion):
    """
    How far the doors of a piece of furniture stand open.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "how far its doors stand open"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return OpeningOf

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return isinstance(thing, HasDoors | ShelfLayer)

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        doors = self.ask(question=DoorsOf(furniture=thing)).holds
        openings = {
            each.root.name.name: self.ask(question=OpeningOf(part=each)).holds
            for each in doors
        }
        openings = {
            door: opening
            for door, opening in sorted(openings.items())
            if isinstance(opening, int | float)
        }
        if not openings:
            return self.tell_not_known(
                words=f"nobody knows whether the doors of {name} are open"
            )
        written = ", ".join(f"{door} {each:.0%}" for door, each in openings.items())
        amounts = tuple(Amount(value=each) for each in sorted(openings.values()))
        return self.tell(
            words=f"the doors of {name} stand open so far: {written}",
            what=SeveralAmounts(amounts=amounts),
        )


@dataclass(eq=False, kw_only=True)
class WhetherUpright(KnownQuestion):
    """
    Whether something is upright.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "whether it is upright"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return IsUpright

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return can_be_moved(thing=thing)

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        is_upright = bool(self.ask(question=IsUpright(thing=thing)).holds)
        verb = "is" if is_upright else "is not"
        return self.tell(
            words=f"{name} {verb} upright", what=YesOrNoIs(is_so=is_upright)
        )


@dataclass(eq=False, kw_only=True)
class WhatIsNoted(KnownQuestion):
    """
    What somebody has noted of something.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "what somebody has noted of it"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return NotedOf

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether it makes sense to ask it of a thing.
        """
        return bool(self._names(thing=thing))

    def _names(self, *, thing: HasRootBody) -> list[str]:
        """
        :return: Of what something was noted, without what CRAM keeps for itself.
        """
        own = {each.name for each in fields(IsGraspable)}
        names = self.ask(question=NamesNotedOf(thing=thing)).holds
        return [each for each in names if each not in own and not each.startswith("_")]

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        names = self._names(thing=thing)
        noted = {
            each: self.ask(question=NotedOf(thing=thing, name=each)).holds
            for each in names
        }
        if not noted:
            return self.tell_not_known(words=f"nobody has noted anything of {name}")
        written = ", ".join(
            f"{key.replace('_', ' ')} {value}" for key, value in noted.items()
        )
        values = tuple(
            NotedValue(name=key, value=value) for key, value in noted.items()
        )
        return self.tell(
            words=f"of {name} somebody has noted: {written}",
            what=Notes(values=values),
            source=FactSource.NOTED,
        )


@dataclass(eq=False, kw_only=True)
class WhetherInView(KnownQuestion):
    """
    Whether the robot sees something from where it is.
    """

    @classproperty
    def name(cls) -> str:
        """
        The question in a few words.
        """
        return "whether the robot sees it now"

    @classproperty
    def answered_by(cls) -> type:
        """
        The predicate that answers it.
        """
        return IsVisible

    @property
    def _robots(self) -> list[AbstractRobot]:
        """
        Every robot in the world.
        """
        return [
            each
            for each in self.world.world.semantic_annotations
            if isinstance(each, AbstractRobot)
        ]

    def applies_to(self, *, thing: HasRootBody) -> bool:
        """
        :return: Whether there is one robot, so that it is clear which one is meant.
        """
        return len(self._robots) == 1

    def answer(self, *, thing: HasRootBody, name: str) -> Fact:
        (robot,) = self._robots
        is_seen = self.ask(question=IsVisible(thing=thing, robot=robot)).holds
        if is_seen is NOT_KNOWN:
            return self.tell_not_known(
                words=f"nobody knows whether the robot sees {name}"
            )
        verb = "sees" if is_seen else "does not see"
        return self.tell(
            words=f"the robot {verb} {name} from where it is now",
            what=YesOrNoIs(is_so=is_seen),
        )


# %% all of them for one step


def known_questions(
    *,
    world: WorldAgent,
    things: Mapping[str, HasRootBody],
) -> list[WorldQuestion]:
    """
    :param things: By the name in the step, everything that can be asked about: what
        takes part by its role, and the options by their names.
    :return: The questions that make sense for at least one of the things.
    """
    found = []
    for kind in KnownQuestion.all_kinds():
        question = kind(world=world)
        about = {
            name: thing
            for name, thing in things.items()
            if question.applies_to(thing=thing)
        }
        if about:
            found.append(_offered(question=question, about=about))
    return found


def _offered(
    *, question: KnownQuestion, about: Mapping[str, HasRootBody]
) -> WorldQuestion:
    """
    :param about: By name, what the question can be asked of.
    :return: The question as the coordinator shows it to its model.
    """
    return WorldQuestion(
        name=question.name,
        answered_by=question.answered_by.__name__,
        about=[*about],
        look=lambda name: question.answer(thing=about[name], name=name),
    )
