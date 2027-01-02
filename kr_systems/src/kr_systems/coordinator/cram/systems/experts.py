"""
How each of the five systems is asked.

Each says what it is for, puts a question to its system in that system's own way, and
hands on what comes back. None of the systems is changed, and none hears of another.

What they need to know of a step is in its :attr:`~kr_systems.coordinator.step.Step.given`, see
:class:`~kr_systems.coordinator.cram.systems.given.GivenWithStep`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from kr_systems.knowledge_systems.causal import (
    CausalModel,
    Change,
    Limits,
    Mishap,
    Role,
    Run,
)
from kr_systems.knowledge_systems.causal import Quantity as WhatIsMeasured
from kr_systems.knowledge_systems.causal import SourceOfNumber
from kr_systems.knowledge_systems.causal import action_called as causes_of
from kr_systems.knowledge_systems.causal import joined_called
from kr_systems.knowledge_systems.causal.digital_twin import CausalSystem
from kr_systems.knowledge_systems.image_schemas.actions import action_called
from kr_systems.knowledge_systems.image_schemas.digital_twin import ImageSchemas
from kr_systems import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    Happening,
    Learned,
    NotKnown,
    Statement,
)
from kr_systems.learned import write_json
from kr_systems.knowledge_systems.frames.coraplex import Advice, DesignatorAdvisor
from kr_systems.knowledge_systems.frames import FrameGenerator, KnowledgeBase, household
from kr_systems.knowledge_systems.frames.asking.known import KnownSlot
from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld, Beliefs
from kr_systems.knowledge_systems.frames.knowledge.evidence import Episode
from kr_systems.knowledge_systems.frames.knowledge.evidence import Source as Observed
from kr_systems.knowledge_systems.frames.knowledge.placing import GUESSED
from kr_systems.knowledge_systems.frames.digital_twin import (
    AnnotationDescriber,
    Frames,
    WorldReader,
    household_knowledge,
)
from kr_systems.knowledge_systems.physics.forecasts import (
    CrushForecast,
    GripForecast,
    SpillForecast,
)
from kr_systems.knowledge_systems.properties import About
from kr_systems.knowledge_systems.properties.actions import action_with
from kr_systems.knowledge_systems.properties.advice import Advice as PieceOfAdvice
from kr_systems.knowledge_systems.properties.values import NoSuchName, Quantity
from kr_systems.finding_out_actions import ActionFinding
from kr_systems.knowledge_systems.properties.digital_twin import Properties
from kr_systems.knowledge_systems.properties.things import GENERAL, Thing
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import World
from kr_systems.world.world_agent import annotation_of
from kr_systems.knowledge_systems.sensorimotor import Action as PredictedAction
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem
from kr_systems.knowledge_systems.sensorimotor.events import FlowEnds, full_name_of
from kr_systems.knowledge_systems.sensorimotor.memory import KEPT
from kr_systems.knowledge_systems.sensorimotor.words import Source as Remembered
from typing_extensions import TYPE_CHECKING, Any, Mapping, Sequence

from kr_systems.coordinator import (
    Cause,
    Ended,
    Ending,
    Expert,
    Measured,
    Option,
    Rather,
    Result,
    Said,
    Says,
    Source,
    Step,
    Structure,
    Topic,
    Trouble,
    Value,
    Wanted,
    WentWrong,
)
from kr_systems.coordinator.cram.action.ways import NumberName
from kr_systems.coordinator.cram.exceptions import FramesCannotSay
from kr_systems.coordinator.cram.systems.given import GivenWithStep
from kr_systems.coordinator.cram.systems.learning import (
    GoesAlong,
    PhaseFollower,
    SceneFollower,
    Shown,
    ShownVariableReader,
    WhatItShows,
)
from kr_systems.coordinator.cram.systems.physics import SettingName, SpeedField
from kr_systems.coordinator.cram.systems.structures import (
    HazardAround,
    MechanismOf,
    PhaseOf,
    SceneOf,
    SlotFiller,
    VariableIs,
    advice_structure,
)

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


# %% frames


@dataclass(kw_only=True)
class ReaderOfAKnownPlace(WorldReader):
    """
    Reads the world for the frames.

    If no room is annotated in it, the frames would have to recognise it by its
    furniture, and ask a model if they cannot. But whoever connects them says what sort
    of place it is, so that is passed on.
    """

    def beliefs(self, *args: Any, **more: Any) -> Beliefs:
        """
        :return: The believed world, with the sort of place that it is.
        """
        found = super().beliefs(*args, **more)
        if found.room:
            return found
        return dataclasses.replace(found, room=self.context)


@dataclass(eq=False, kw_only=True)
class FramesExpert(Expert):
    """
    Asks the frames.
    """

    name: str = "frames"
    """
    What it is called.
    """

    is_for: str = (
        "What is usual: what usually plays which part in an action, and where things are "
        "usually kept, with what is most usual first."
    )
    """
    What the system is for, in its own words.
    """

    topics: Sequence[Topic] = (
        Topic(
            name="what is usual",
            words="what usually fills each part of the action that is still open, the "
            "most usual first",
        ),
    )
    """
    The sorts of questions that it can answer.
    """

    world: World
    """
    The world that the frames are asked about.
    """

    context: str
    """
    The sort of place that the world is, such as ``kitchen``.
    """

    knowledge: KnowledgeBase | None = None
    """
    What the frames know.

    Without one, it is read from the file, or begun anew.
    """

    learned: Path | None = None
    """
    A file for what a model says of things that have no frame yet.
    """

    reader: ReaderOfAKnownPlace = field(init=False)
    """
    Reads the world for the frames.
    """

    advisor: DesignatorAdvisor = field(init=False)
    """
    Says what the frames think of a designator.
    """

    _given: dict[int, Advice] = field(default_factory=dict, init=False, repr=False)
    """
    By step, what the frames said, until the step is over.
    """

    def __post_init__(self) -> None:
        """
        Has the frames go by all that is written down for households, and by what was
        learned before, if there is any.
        """
        self.reader = ReaderOfAKnownPlace(world=self.world, context=self.context)
        if self.knowledge is not None:
            self._use(knowledge=self.knowledge)
        else:
            self._use(knowledge=household_knowledge(self.learned))

    @property
    def _describer(self) -> AnnotationDescriber:
        """
        Whoever describes what has no frame.
        """
        return AnnotationDescriber(other=household())

    def _use(self, *, knowledge: KnowledgeBase) -> None:
        """
        Has the frames go by some knowledge from now on.
        """
        self.knowledge, self.system = knowledge, Frames(knowledge=knowledge)
        self.advisor = DesignatorAdvisor(
            generator=FrameGenerator(knowledge=knowledge), reader=self.reader
        )

    def _read_knowledge(self) -> None:
        """
        Has the frames go by what is in the file.
        """
        self._use(knowledge=KnowledgeBase.load(self.learned, self._describer))

    # %% asking

    def answer(self, *, topic: str, step: Step) -> list[Said]:
        """
        :raises FramesCannotSay: If they have no advice.
        """
        advice = self._advice(step=step)
        self._given[id(step)] = advice
        if advice.problem:
            raise FramesCannotSay(problem=advice.problem)
        return UsualFillers(expert=self, step=step, advice=advice).statements()

    def _advice(self, *, step: Step) -> Advice:
        """
        Something that the frames have only just had described they can put in another
        order than once it is read from the file.

        So it is read from there at once, and what is said now is what will be said the
        next time.

        :return: What the frames say.
        """
        advice = self._ask_advisor(given=step.given)
        if self.learned is None:
            return advice
        before = self.learned.read_text() if self.learned.exists() else None
        self._save(step=step)
        if self.learned.read_text() == before:
            return advice
        self._read_knowledge()
        return self._ask_advisor(given=step.given)

    def _ask_advisor(self, *, given: GivenWithStep) -> Advice:
        """
        :return: What the frames say with what they know now.
        """
        (advice,) = self.advisor.advise(given.designator, **given.told)
        return advice

    # %% keeping

    def _save(self, *, step: Step) -> None:
        """
        Writes down what the frames know, without what shows nothing of what is usual.

        The frames take in where things stand whenever they are asked. Where the robot
        itself has put something shows nothing of where such things belong, and neither
        does where something stands that is to be put elsewhere.
        """
        self.knowledge.save(self.learned)
        own_doing = step.coordinator.own_doing
        own = {
            self.reader.name_of(each)
            for each in self.reader.things()
            if each.root.name.name in own_doing
        }
        if step.given.is_a_place:
            own.add(self.reader.name_of(step.given.thing))
        content = json.loads(self.learned.read_text())
        evidence = [
            each
            for each in content["evidence"]
            if each["individual"] not in own or each["slot"] != "location"
        ]
        if len(evidence) < len(content["evidence"]):
            write_json(self.learned, content | {"evidence": evidence})

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        Finds out whether the frame of the action fitted: what it says of how things are
        afterwards is held against the digital twin.

        A frame that fits often is established. That says nothing about what is usual,
        since it was the robot that did it.
        """
        advice = self._given.pop(id(step), None)
        if advice is None or advice.frame is None:
            return []
        chosen = self._checkable_choices(step=step, advice=advice)
        outcome = self.advisor.check(advice, **chosen)
        looked = [each for each in outcome.findings if each.evidence]
        if not looked:
            return []
        kind = advice.frame.kind
        if outcome.is_as_expected:
            seen_in = (
                Observed.SIMULATION if source.is_simulation else Observed.EXECUTION
            )
            episode = Episode(
                context=self.reader.context, source=seen_in, confirmed=[kind]
            )
            self.knowledge.absorb(episode)
            words = f"that the frame of {kind} fitted: {'; '.join(map(str, looked))}"
        else:
            differences = "; ".join(map(str, outcome.differences))
            words = f"that the frame of {kind} did not fit: {differences}"
            self.knowledge.note(kind, words)
        if self.learned is not None:
            self._save(step=step)
        return [words]

    def _checkable_choices(
        self, *, step: Step, advice: Advice
    ) -> dict[str, HasRootBody]:
        """
        Of furniture it cannot be told, since the frame lists where such a thing may be.

        :return: By role, what was chosen, as far as the frame can be held against it.
        """
        roles = {part.role for part in advice.fields if part.role}
        bodies = {each.root for each in self.reader.things()}
        found = {}
        for name, decision in step.decisions.items():
            chosen = None if decision.chosen is None else decision.chosen.thing
            if not isinstance(chosen, HasRootBody) or chosen.root not in bodies:
                continue
            role = step.given.role_of_field(field_name=name)
            if role in roles:
                found[role] = chosen
        return found


@dataclass(kw_only=True)
class UsualFillers:
    """
    Turns what the frames say of an action into statements about the options of a step.
    """

    expert: FramesExpert
    """
    Whoever asked the frames.
    """

    step: Step
    """
    The step that the options are from.
    """

    advice: Advice
    """
    What the frames say.
    """

    def statements(self) -> list[Said]:
        """
        Things that are equally usual come in no order, so they are sorted by name.

        :return: What the frames say of each option that they know something of.
        """
        behind = self._statement_behind()
        found: dict[str, Said] = {}
        for part in self.advice.open_fields:
            for rank, group in enumerate(part.by_rank):
                for thing in sorted(group, key=lambda each: str(each.root.name)):
                    option = self._option_with(thing=thing)
                    if option is None or option.name in found:
                        continue
                    found[option.name] = self._statement(
                        part=part, rank=rank, thing=thing, option=option, behind=behind
                    )
        return [*found.values()]

    @property
    def _given(self) -> GivenWithStep:
        """
        What the step is about.
        """
        return self.step.given

    @property
    def _reader(self) -> WorldReader:
        """
        What reads the world for the frames.
        """
        return self.expert.reader

    @functools.cached_property
    def _frame_of_thing(self) -> str:
        """
        The name of the frame for what the action is about.
        """
        return self._reader.correspondence.frame_name(type(self._given.thing))

    @functools.cached_property
    def _is_described(self) -> bool:
        """
        Whether the frame of the thing is known, and not only a guess.
        """
        knowledge, name = self.expert.knowledge, self._frame_of_thing
        if not knowledge.knows(name):
            return False
        return knowledge.origin(knowledge.kind(name)) not in GUESSED

    @functools.cached_property
    def _believed_world(self) -> BelievedWorld:
        """
        The world as the frames see it now.
        """
        return BelievedWorld.of(self._reader.beliefs())

    def _option_with(self, *, thing: HasRootBody) -> Option | None:
        """
        :return: The option that something is. A shelf stands for the furniture that it
            is in.
        """
        options = {
            option.thing.root: option
            for option in self.step.options
            if isinstance(option.thing, HasRootBody)
        }
        parent = thing.root.parent_kinematic_structure_entity
        return options.get(thing.root) or options.get(parent)

    def _statement(
        self,
        *,
        part: Any,
        rank: int,
        thing: HasRootBody,
        option: Option,
        behind: Statement | None,
    ) -> Said:
        """
        :param part: What the frames say of the open field.
        :param rank: How many groups are more usual.
        :param behind: What the frame says of where the thing is kept.
        :return: The statement about one option.
        """
        entity = self._reader.name_of(thing)
        candidates = part.choice.candidates if part.choice else ()
        # if one is in there several times, the last one counts
        named = {each.entity: each for each in candidates}
        candidate = named.get(entity)
        fit = "possible" if candidate is None else str(candidate.fit)
        is_usual = self._is_described and fit == "usual"
        if is_usual:
            verdict = "is usual here"
        elif self._is_described:
            verdict = "would do instead"
        else:
            verdict = "is a guess, since nobody has described such a thing"
        because = "; ".join(() if candidate is None else candidate.because)
        order = self._order_words(rank=rank)
        is_a_place = self._given.is_a_place
        return Said(
            expert=self.expert,
            words=f"{option.name} {verdict}: {because} ({order})",
            original=behind,
            option=option.name,
            says=Says.FOR,
            rank=rank,
            is_makeshift=not is_usual,
            what=SlotFiller(
                frame=self._frame_of_thing if is_a_place else self.advice.frame.kind,
                slot="location" if is_a_place else part.role or part.name,
                filler=option.sort,
                fit=fit,
                rank=rank,
                has=tuple(sorted({*self._believed_world.built_with(entity)})),
            ),
        )

    @staticmethod
    def _order_words(*, rank: int) -> str:
        """
        :return: How many sorts are more usual, in words.
        """
        match rank:
            case 0:
                return "nothing is more usual"
            case 1:
                return "1 other sort is more usual"
            case _:
                return f"{rank} other sorts are more usual"

    def _statement_behind(self) -> Statement | None:
        """
        :return: What the frame of the thing itself says of where it is kept.
        """
        if not self._given.is_a_place:
            return None
        kind = self._given.kind_of_thing
        # what has only just been learned is seen by the next one of these
        frames = Frames(knowledge=self.expert.knowledge)
        slots = (each for each in frames.statements if isinstance(each, KnownSlot))
        return next(
            (
                each
                for each in slots
                if str(each.frame) == kind and each.name == "location"
            ),
            None,
        )


# %% properties


@dataclass(eq=False, kw_only=True)
class PropertiesExpert(Expert):
    """
    Asks the properties.
    """

    name: str = "properties"
    """
    What it is called.
    """

    is_for: str = (
        "What things are like: material, shape, weight and what can happen to them, such "
        "as breaking or spilling, and so what to mind when handling them."
    )
    """
    What the system is for, in its own words.
    """

    topics: Sequence[Topic] = (
        Topic(
            name="what to mind",
            words="what the thing that is moved is like, what could happen to it in this "
            "action, and how to prevent that",
            warns=True,
        ),
        Topic(
            name="what stands around",
            words="what could happen to the things around if the hand, or what it holds, "
            "runs into them",
            warns=True,
        ),
        Topic(
            name="what suits",
            words="whether any of the options does not suit for this",
            warns=True,
        ),
    )
    """
    The sorts of questions that it can answer.
    """

    system: Properties = field(default_factory=Properties)
    """
    What the things are like.
    """

    seen: Path | None = None
    """
    A file for what was measured of things.

    The system itself only keeps that as long as it runs.
    """

    _measured_before: Learned = field(init=False, repr=False)
    """
    What was measured of things.
    """

    def __post_init__(self) -> None:
        """
        Tells the system what was measured in earlier runs.
        """
        self._measured_before = Learned(self.seen, sorts=("seen",))
        for each in self._measured_before["seen"].values():
            self._observe(seen=each["answer"], source=each["model"])

    # %% asking

    def answer(self, *, topic: str, step: Step) -> list[Said]:
        match topic:
            case "what to mind":
                advice = self._advice(given=step.given)
                return [
                    self._statement(advice=each, given=step.given) for each in advice
                ] + self._meanwhile(given=step.given)
            case "what stands around":
                return self._hazards_around(given=step.given)
            case _:
                return self._unsuitable_options(step=step)

    def _advice(
        self, *, given: GivenWithStep, **more: HasRootBody
    ) -> list[PieceOfAdvice]:
        """
        :param more: By role, what else takes part.
        :return: What the properties advise.
        """
        known = {
            given.role_in_properties(field_name=name): each
            for name, each in given.things.items()
        }
        return self.system.advice(given.action_for_properties, **known, **more)

    def _meanwhile(self, *, given: GivenWithStep) -> list[Said]:
        """
        :return: What to mind of the things that other hands hold meanwhile, whatever
            this one does.
        """
        happens = {"thing": frozenset({Happening.HELD})}
        holding = action_with("Holding", happens)
        return [
            self._statement(advice=each, given=given, option=None)
            for thing in given.held_meanwhile
            for each in self.system.advice(holding, thing=thing)
        ]

    def _unsuitable_options(self, *, step: Step) -> list[Said]:
        """
        :return: What keeps options from playing the part that is open.
        """
        given = step.given
        if given.open_field is None:
            return []
        found, role = [], given.role_in_properties(field_name=given.open_field)
        for option in step.options:
            found += [
                self._statement(advice=each, given=given, option=option)
                for each in self._advice(given=given, **{role: option.thing})
                if each.about is About.DOES_NOT_SUIT and each.role == role
            ]
        return found

    def _hazards_around(self, *, given: GivenWithStep) -> list[Said]:
        """
        The same of several is said once.

        :return: What nobody wants to be brought out in any of the things around.
        """
        by_trait: dict[str, list[Any]] = {}
        for thing in given.around:
            for each in self.system.of(thing).hazards:
                if each.can_be_realised() is not False:
                    by_trait.setdefault(each.trait, []).append(each)
        found = []
        for trait, hazards in by_trait.items():
            first = hazards[0]
            bearers = ", ".join(str(each.bearer) for each in hazards)
            trigger = first.trigger.removeprefix("it ")
            found.append(
                Said(
                    expert=self,
                    words=f"Beside it stand things that are {trait}: {bearers}. "
                    f"If one of them {trigger}, {first.then}",
                    original=first.bearer.details(trait),
                    what=HazardAround.from_hazard(hazard=first),
                    is_whatever_is_taken=True,
                )
            )
        return found

    def _statement(
        self,
        *,
        advice: PieceOfAdvice,
        given: GivenWithStep,
        option: Option | None = None,
    ) -> Said:
        """
        How far the hand has to open is about the usual grasp.

        For each way of holding it, the world says it itself.

        :param option: What it speaks against, if it is about an option.
        :return: A piece of advice as a statement.
        """
        about = advice.thing if option is None else option.name
        speaks = {} if option is None else {"option": option.name, "says": Says.AGAINST}
        return Said(
            expert=self,
            words=f"{about}: {advice.words}, because {advice.because}",
            original=advice.thing.details(advice.trait) if advice.trait else None,
            what=advice_structure(advice),
            is_whatever_is_taken=given.is_a_grasp and advice.about is About.MEASURE,
            is_unseen=advice.is_unseen,
            **speaks,
        )

    # %% values

    def values(self, *, step: Step) -> list[Value]:
        """
        What such a thing would do follows from the rest, and is no value.
        """
        return ValuesOfThing(expert=self, given=step.given).values()

    # %% keeping

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        Holds what was measured against what is usual of such things.

        How it is with a single thing is said by the world, and may be otherwise the
        next time.
        """
        found = {}
        for each in ending.checked:
            value = each.value
            if value.source != self.name:
                continue
            if self.system.of(value.kind).details(value.property_name).is_known:
                found[value.property_name] = {
                    "kind": value.kind,
                    "property": value.property_name,
                    "value": each.measured.value,
                    "situation": step.situation,
                    "is_simulation": source.is_simulation,
                    "rests_on": [*source.rests_on],
                }
        learned = []
        for name, seen in found.items():
            key = f"{seen['kind']} {name} {step.situation}"
            self._measured_before.note("seen", key, seen, source.name)
            self._observe(seen=seen, source=source.name)
            learned.append(self._words(seen=seen))
        return learned

    def _observe(self, *, seen: Mapping[str, Any], source: str) -> None:
        """
        Tells the system what was measured.

        It may have changed since, and not know the kind or the property any more.

        :param seen: The kind of thing, the property and the value.
        :param source: Who measured it.
        """
        with contextlib.suppress(NoSuchName):
            self.system.observe(
                seen["kind"],
                seen["property"],
                seen["value"],
                source=source,
                is_simulation=seen.get("is_simulation", True),
                rests_on=tuple(seen.get("rests_on", ())),
            )

    @staticmethod
    def _words(*, seen: Mapping[str, Any]) -> str:
        """
        :return: What was measured, in words.
        """
        name, value = seen["property"], seen["value"]
        if isinstance(value, float):
            name, value = name.replace("_", " "), f"{value:.3g}"
        return f"that {name} was {value} of a {seen['kind']}"


@dataclass(kw_only=True)
class ValuesOfThing:
    """
    What the properties know of the thing that an action is about.

    Each value comes with whether the world says so, by a note or by itself, or what it
    follows from, or that such things are usually so.
    """

    expert: PropertiesExpert
    """
    Whoever is asked.
    """

    given: GivenWithStep
    """
    What the step is about.
    """

    _made: dict[str, Value] = field(default_factory=dict, init=False)
    """
    By property, the values so far.
    """

    @functools.cached_property
    def _thing(self) -> Thing:
        """
        The thing, as the properties see it.

        One of an unknown kind is one of which nothing is known.
        """
        found = self.expert.system.of(self.given.thing)
        return found if isinstance(found, Thing) else Thing(name=self.given.thing_name)

    def values(self) -> list[Value]:
        """
        If nobody has described such things, the rest is what is usual of a more general
        kind.

        :return: Everything that is known of the thing.
        """
        found = {
            name: each
            for name, each in self._thing.properties.items()
            if str(each.layer) != "disposition"
        }
        known = [
            self._value(name=name) for name, each in found.items() if each.is_known
        ]
        if type(self._thing) not in GENERAL:
            return known
        unknown = (name for name, each in found.items() if not each.is_known)
        return known + [
            each for name in unknown if (each := self._general_value(name=name))
        ]

    def _general_value(self, *, name: str) -> Value | None:
        """
        :return: What is usual of a more general kind, or None if nothing is known there
            either.
        """
        found = self.expert.system.find_out(thing=self.given.thing, property_name=name)
        if not found.is_carried_over or found.value is DOES_NOT_APPLY:
            return None
        return Value(
            thing=self.given.thing_name,
            kind=self.given.kind_of_thing,
            property_name=name,
            value=self._plain(value=found.value),
            source=self.expert.name,
            said_by=found.source.said_by,
        )

    @staticmethod
    def _plain(*, value: Any) -> Any:
        """
        :return: The value without its range and unit, if it has one.
        """
        return float(value) if isinstance(value, Quantity) else value

    def _value(self, *, name: str) -> Value:
        """
        :return: The value of a property. Each is only made once.
        """
        if name in self._made:
            return self._made[name]
        found = self._thing.details(name)
        value = self._plain(value=found.value) if found.is_known else None
        about = {
            "thing": self.given.thing_name,
            "kind": self.given.kind_of_thing,
            "property_name": name,
            "value": value,
        }
        made = Value(**about, source=self.expert.name, said_by=found.said_by)
        self._made[name] = made
        if str(found.origin) == "world":
            source = self._source_in_world(name=name)
            made.got_from = [Value(**about, source=source, is_a_fact=True)]
        else:
            others = (each for each in found.rests_on if each != name)
            made.got_from = [self._value(name=each) for each in others]
        return made

    def _source_in_world(self, *, name: str) -> str:
        """
        :return: Whether somebody noted a property, or the world says so by itself.
        """
        body = self.given.thing.root
        notes = (
            vars(each)
            for each in body._world.semantic_annotations
            if isinstance(each, HasRootBody) and each.root is body
        )
        is_noted = any(
            isinstance(note.get(name), bool | int | float | str) for note in notes
        )
        return f"a note about {body.name.name}" if is_noted else "the digital twin"


# %% going along with an action


@dataclass(eq=False, kw_only=True)
class FollowingExpert(Expert, ABC):
    """
    A system that also looks while the robot carries out an action.
    """

    followers: dict[int, GoesAlong] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    By step, whoever goes along with it, until the system has learned from it.
    """

    @abstractmethod
    def make_follower(self, *, one: OneAction) -> GoesAlong:
        """
        :return: What goes along with an action and sees what this system needs.
        """

    def follow(self, *, one: OneAction) -> GoesAlong:
        """
        :return: What goes along with an action, and is kept until its step is over.
        """
        follower = self.make_follower(one=one)
        self.followers[id(one.step)] = follower
        return follower


# %% sensorimotor phases


@dataclass(eq=False, kw_only=True)
class FlanaganExpert(FollowingExpert):
    """
    Asks the Flanagan system.
    """

    name: str = "flanagan"
    """
    What it is called.
    """

    is_for: str = (
        "How a movement of the hand goes: its phases, which contact ends each of them, "
        "what has to be so before, and what to do if a contact does not come as "
        "predicted."
    )
    """
    What the system is for, in its own words.
    """

    topics: Sequence[Topic] = (
        Topic(
            name="how it goes",
            words="the phases of the movement, what ends each, and what to do if that "
            "does not come",
        ),
    )
    """
    The sorts of questions that it can answer.
    """

    answers_at_once: bool = True
    """
    It says the same whether or not a model is lent to it.
    """

    system: SensorimotorSystem = field(default_factory=SensorimotorSystem)
    """
    How a movement goes.
    """

    def answer(self, *, topic: str, step: Step) -> list[Said]:
        given, roles = step.given, step.given.roles()
        found = self.system.find_out(action=given.action_name, **roles)
        role_by_name = {name: role for role, name in roles.items()}
        return [
            Said(
                expert=self,
                words=f"{phase.name}: {phase.motion}, until {phase.subgoal}. "
                f"If that does not come: {phase.if_missing}{found.caveat}",
                original=phase,
                what=PhaseOf.from_phase(
                    phase=phase, action=step.name, roles=role_by_name
                ),
                is_whatever_is_taken=given.is_a_grasp,
                is_makeshift=found.is_carried_over,
            )
            for phase in found.description.phases
        ]

    def make_follower(self, *, one: OneAction) -> PhaseFollower:
        return PhaseFollower(system=self.system, one=one)

    def _followed(self, *, step: Step) -> Sequence[PredictedAction]:
        """
        :return: What it predicted for this step and was compared while the robot moved,
            one for each movement that has phases.
        """
        follower = self.followers.get(id(step))
        return () if follower is None else follower.compared

    def measured(self, *, step: Step, source: Source) -> list[Measured]:
        """
        What was felt of the thing at an event that tells of it, such as how full it was
        by when it began to run.

        Once nothing runs any more, it is less because something has run out.
        """
        return [
            Measured(
                thing=step.given.thing_name,
                property_name=name.replace(" ", "_"),
                value=value,
                how=f"when {event}",
            )
            for action in self._followed(step=step)
            for event in action.events
            if event.observed is not None and not isinstance(event, FlowEnds)
            for name, value in (event.observed.measured or {}).items()
            if name in event.tells
        ]

    def look_back(self, *, step: Step, source: Source) -> list[Said]:
        """
        What it predicted for this movement was compared while the robot moved.

        A prediction rests on values, and a system that says what usually is the reason
        of a difference also says which value that would be. So a prediction that did
        not come true leads to that value, and from there to whoever it is from.
        """
        found = []
        for event in (
            each for one in self._followed(step=step) for each in one.problems
        ):
            words = (
                f"{event.phase}: predicted {event}, and it came out as {event.outcome}"
            )
            went_by = self._value_behind(step=step, event=event)
            found.append(
                Said(expert=self, words=words, original=event, went_by=went_by)
            )
        return found

    def _value_behind(self, *, step: Step, event: Any) -> Value | None:
        """
        :param event: What was predicted and came out otherwise.
        :return: The value that the prediction rested on, if the system says which.
        """
        names = [each.property for each in event.surprises]
        if not names and event.correction is not None and event.correction.updates:
            names = [event.correction.updates]
        if not names:
            return None
        name, belief = names[0].replace(" ", "_"), event.beliefs.get(names[0])
        said = [
            each
            for each in step.values
            if each.property_name == name and each.source != self.name
        ]
        is_own = belief is not None and self._is_own(belief=belief)
        if not is_own and not said:
            return None
        used = [] if is_own else [step.reliable_value(property_name=name) or said[0]]
        return Value(
            thing=step.given.thing_name,
            kind=step.given.kind_of_thing,
            property_name=name,
            value=None if belief is None else belief.value,
            source=self.name,
            got_from=used,
        )

    @staticmethod
    def _is_own(*, belief: Any) -> bool:
        """
        :return: Whether it went by what it remembers itself.
        """
        own = (str(Remembered.THIS_THING), str(Remembered.ITS_KIND))
        return belief.value is not None and str(belief.source) in own

    def values(self, *, step: Step) -> list[Value]:
        """
        What it remembers to have felt of this very thing.
        """
        full_name = full_name_of(step.given.thing.root)
        return [
            Value(
                thing=step.given.thing_name,
                kind=step.given.kind_of_thing,
                property_name=each.property.replace(" ", "_"),
                value=each.value,
                source=self.name,
            )
            for each in self.system.memory.entries
            if each.thing == full_name
            and each.property in KEPT
            and each.value is not None
        ]

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        It learns by itself while the robot moves, see
        :class:`kr_systems.knowledge_systems.sensorimotor.digital_twin.EventWatcher`.

        Here it is only said what that was.
        """
        follower = self.followers.pop(id(step), None)
        return [] if follower is None else [f"the {each}" for each in follower.learned]


# %% image schemas


@dataclass(eq=False, kw_only=True)
class ImageSchemasExpert(FollowingExpert):
    """
    Asks the image schemas.
    """

    name: str = "image schemas"
    """
    What it is called.
    """

    is_for: str = (
        "How the things are related in space while something happens, scene by scene: "
        "what is in, on, held by or blocked by what, and how that changes."
    )
    """
    What the system is for, in its own words.
    """

    topics: Sequence[Topic] = (
        Topic(
            name="scenes",
            words="the scenes of what happens, and which relations hold at the end",
        ),
    )
    """
    The sorts of questions that it can answer.
    """

    answers_at_once: bool = True
    """
    It says the same whether or not a model is lent to it.
    """

    system: ImageSchemas = field(default_factory=ImageSchemas)
    """
    How things are related in space.
    """

    def make_follower(self, *, one: OneAction) -> SceneFollower:
        return SceneFollower(system=self.system, one=one)

    def answer(self, *, topic: str, step: Step) -> list[Said]:
        action = step.given.action
        roles = step.given.roles(allowed=action_called(action).roles or None)
        found = self.system.find_out(action=action, **roles)
        role_by_name = {name: role for role, name in roles.items()}
        return [
            Said(
                expert=self,
                words=f"scene {scene}{found.caveat}",
                original=scene,
                what=SceneOf.from_scene(
                    scene=scene, action=step.name, roles=role_by_name
                ),
                is_whatever_is_taken=step.given.is_a_grasp,
                is_makeshift=found.is_carried_over,
            )
            for scene in found.description.scenes
        ]

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        Keeps which scenes were seen and what held at the end, as evidence for or
        against what a model said of such an event.

        Nothing is kept if a scene was missed and something in the event cannot be seen
        here, such as a liquid, since it may only not have been noticed.
        """
        follower = self.followers.pop(id(step), None)
        following = None if follower is None else follower.following
        if following is None or not following.glimpses:
            return []
        event = following.event
        scenes = [{*map(str, each.relations)} for each in event.scenes]
        changing = {
            each
            for earlier, later in itertools.pairwise(scenes)
            for each in earlier ^ later
        }
        told = {
            str(each.schema) for each in following.changes if each.holds is not None
        }
        if following.unseen and changing - told:
            return []
        run = following.summary
        self.system.remember(following)
        words = f"of {event.name} that {len(run.seen)} of {len(event.scenes)} scenes were seen"
        if run.missing:
            words += f", and at the end this was missing: {', '.join(run.missing)}"
        return [words]


# %% causes


class QuantityDecided(Enum):
    """
    What the numbers that the robot decides are numbers of, for the causes.
    """

    LOWERING = SpeedField.LOWER, WhatIsMeasured.LOWERING_SPEED
    CARRYING = SpeedField.CARRY, WhatIsMeasured.CARRYING_SPEED
    TURNING = NumberName.TURNING_SPEED, WhatIsMeasured.TURNING_SPEED
    PRESSING = SettingName.PRESS, WhatIsMeasured.FINGER_PRESS
    DRIVING = NumberName.OBSTACLE_CLEARANCE, WhatIsMeasured.CLEARANCE_OF_THE_BASE
    KEEPING_AWAY = NumberName.DISTANCE_TO_KEEP, WhatIsMeasured.DISTANCE_TO_OTHERS

    @classmethod
    def behind(cls, *, field_name: str) -> WhatIsMeasured | None:
        """
        :return: What the number in a field is a number of; none if it is none that the
            causes know.
        """
        return dict(each.value for each in cls).get(field_name)


def shown_results(step: Step, source: Source) -> dict[Structure, bool]:
    """
    :return: Everything that the source can show and that can be told, whether it had to
        be so or not.
    """
    found = {}
    for each in step.measures:
        if each.kind not in source.shows:
            continue
        holds = each.look(step).holds
        if holds is not NOT_KNOWN:
            found[step.measured_result(measure_name=each.name)] = bool(holds)
    return found


@dataclass(eq=False, kw_only=True)
class CausesExpert(Expert):
    """
    Asks the causes.
    """

    name: str = "causes"
    """
    What it is called.
    """

    is_for: str = (
        "What makes an action turn out well or badly: which variables act on which "
        "outcome, by what mechanism, and so what could go wrong and why."
    )
    """
    What the system is for, in its own words.
    """

    topics: Sequence[Topic] = (
        Topic(
            name="what could go wrong",
            words="what makes this action go wrong, and by which mechanism",
            warns=True,
        ),
    )
    """
    The sorts of questions that it can answer.
    """

    answers_at_once: bool = True
    """
    It says the same whether or not a model is lent to it.
    """

    system: CausalSystem = field(default_factory=CausalSystem)
    """
    What acts on what.
    """

    _noted: list[Step] = field(default_factory=list, init=False, repr=False)
    """
    The steps whose latest try was kept already, as it failed.
    """

    def _find_out(self, *, step: Step) -> ActionFinding:
        """
        :return: What makes such an action turn out as it does, and whether that is
            known of this action or of a similar one.
        """
        name = step.given.action_name
        known = causes_of(name) or joined_called(name)
        roles = step.given.roles(allowed=known.roles if known else None)
        things = roles | self._things(step=step, roles=roles)
        return self.system.find_out(action=name, **things)

    def _model(self, *, step: Step) -> CausalModel:
        """
        What the digital twin has measured of the things counts first, and then what the
        properties say of them.

        :return: What makes such an action turn out as it does, with the numbers.
        """
        model = self._find_out(step=step).description
        for property_name, quantity in (
            ("weight", WhatIsMeasured.MASS),
            ("slenderness", WhatIsMeasured.SLENDERNESS),
            ("brittle", WhatIsMeasured.BRITTLENESS),
            ("crushable", WhatIsMeasured.SOFTNESS),
        ):
            value = step.reliable_value(property_name=property_name)
            if value is not None:
                model.tell(
                    quantity=quantity,
                    number=float(value.value),
                    source=SourceOfNumber.PROPERTIES,
                    thing=step.given.thing,
                )
        self.tell_limits(model=model, step=step)
        self._tell_decisions(model=model, step=step, shown_by=step.given.source)
        return model

    def tell_limits(self, *, model: CausalModel, step: Step) -> None:
        """
        Tells a model what the physics worked out that the thing of a step needs and
        bears, before any number is read with it.
        """
        if (limits := self._limits_of_the_press(step=step)) is not None:
            model.fit_scales(quantity=WhatIsMeasured.FINGER_PRESS, limits=limits)
        if (limits := self._limits_of_the_speed(step=step)) is not None:
            model.fit_scales(quantity=WhatIsMeasured.CARRYING_SPEED, limits=limits)
            model.tell(
                quantity=WhatIsMeasured.LOOSE_CONTENTS,
                number=float(math.isfinite(limits.borne)),
                source=SourceOfNumber.PHYSICS,
                thing=step.given.thing,
            )

    @staticmethod
    def _limits_of_the_press(*, step: Step) -> Limits | None:
        """
        :return: How hard the thing has to be pressed and how hard it may be, as the
            physics worked it out; none if it did not, or something is not known.
        """
        thing = next(
            (
                each.original.thing
                for each in step.bounds
                if isinstance(each.original, (GripForecast, CrushForecast))
            ),
            None,
        )
        if thing is None:
            return None
        grip = GripForecast(thing=thing, setting=1.0)
        crush = CrushForecast(thing=thing, setting=1.0)
        needed = grip.careful_setting(wanted_margin=1.0)
        borne = crush.careful_setting(wanted_margin=1.0)
        if isinstance(needed, NotKnown) or isinstance(borne, NotKnown):
            return None
        return Limits(needed=needed, borne=borne, said_by=grip.said_by or crush.said_by)

    @staticmethod
    def _limits_of_the_speed(*, step: Step) -> Limits | None:
        """
        :return: How fast an open thing may be carried until its contents could spill,
            as the physics worked it out; none if it did not, or something is not known.
        """
        spill = next(
            (
                each.original
                for each in step.bounds
                if isinstance(each.original, SpillForecast)
            ),
            None,
        )
        if spill is None:
            return None
        borne = spill.careful_setting(wanted_margin=1.0)
        if isinstance(borne, NotKnown):
            return None
        return Limits(borne=borne, said_by=spill.said_by)

    @staticmethod
    def _things(*, step: Step, roles: Mapping[str, str]) -> dict[str, HasRootBody]:
        """
        :param roles: Who takes part, in words.
        :return: Those of them that are known by now, as things of the digital twin.
        """
        given = step.given
        found = {"object": given.thing}
        decision = step.decisions.get(given.open_field)
        if decision is not None and decision.chosen is not None:
            chosen = annotation_of(thing=decision.chosen.thing)
            last = [
                each for each in roles if each in ("goal", "support", "other support")
            ]
            if chosen is not None and last:
                found[last[-1]] = chosen
        return {role: thing for role, thing in found.items() if role in roles}

    @staticmethod
    def _tell_decisions(
        *, model: CausalModel, step: Step, shown_by: Source | None = None
    ) -> None:
        """
        Tells the numbers that were decided, in the words of the model.

        :param shown_by: Who has seen the run, if only what that one can show a
            difference of is to be told.
        """
        kinds = {each.name: each.shown_by for each in step.numbers}
        for name, decision in {**step.settings, **step.decisions}.items():
            quantity = QuantityDecided.behind(field_name=name)
            if quantity is None or decision.number is None:
                continue
            is_shown = shown_by is None or kinds.get(name) in shown_by.shows
            if is_shown and decision.reached_the_action is not False:
                model.tell(
                    quantity=quantity,
                    number=decision.number,
                    source=SourceOfNumber.PLAN,
                )

    def answer(self, *, topic: str, step: Step) -> list[Said]:
        model = self._model(step=step)
        chosen = [each.name for each in model.variables if each.role is Role.CHOSEN]
        about = f"{', '.join(chosen)} can be chosen"
        found = self._find_out(step=step)
        return [
            Said(
                expert=self,
                words=f"{each} ({about}){found.caveat}",
                original=each,
                what=MechanismOf.from_mechanism(mechanism=each, action=step.name),
                is_makeshift=found.is_carried_over,
            )
            for each in model.mechanisms
        ]

    def wants_to_know(self, *, step: Step) -> Wanted | None:
        """
        What can be looked up afterwards has other words than the variables, so a model
        says once for such actions which of it means what.
        """
        try:
            model = self._model(step=step)
        except Exception:  # noqa: BLE001  it is not known yet, and asked for later
            return None
        source = step.given.source
        about = Shown(
            action=model.name,
            outcomes=tuple(
                VariableIs(variable=each.name, values=tuple(each.values))
                for each in model.variables
                if each.role is Role.FOLLOWS
            ),
            looked_up=tuple(
                step.measured_result(measure_name=each.name)
                for each in step.measures
                if each.kind in source.shows
            ),
            source=source.name,
            shows=tuple(sorted(map(str, source.shows))),
        )
        return Wanted(
            contract=WhatItShows(),
            about=about,
            asked=about,
            read_structures=ShownVariableReader(about=about),
        )

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        Keeps how the run turned out, as far as the source can show it.

        How fast the hand was is left out in a simulation without forces, where nothing
        is spilled at any speed and a wrong mechanism would seem right. Nothing is kept
        either where the action only goes by a similar one.
        """
        if self._find_out(step=step).is_carried_over:
            return []
        was_noted = any(each is step for each in self._noted)
        self._noted = [each for each in self._noted if each is not step]
        observed = self._observed(step=step, source=source)
        if not observed or (was_noted and ending.ended is Ended.NOT_DONE):
            return []
        run = self._run(observed=observed, source=source, noticed=ending.because)
        self._model(step=step).runs.add(run)
        words = ", ".join(f"{name} was {value}" for name, value in observed.items())
        return [f"that {words}"]

    @staticmethod
    def _run(*, observed: Mapping[str, str], source: Source, noticed: str) -> Run:
        """
        :return: One time, as its source has seen it.
        """
        return Run(
            observed=observed,
            source=source.name,
            noticed=noticed,
            is_simulation=source.is_simulation,
            rests_on=source.rests_on,
        )

    def _observed(self, *, step: Step, source: Source) -> dict[str, str]:
        """
        :return: What the results that can be looked up now say of the variables.
        """
        meanings = step.known_for.get(self.name) or ()
        seen = shown_results(step, source) if meanings else {}
        values: dict[str, set[str]] = {}
        for each in meanings:
            if seen.get(each.result) is each.is_so:
                values.setdefault(each.variable, set()).add(each.value)
        # if two results say something different, nobody can tell
        return {
            name: next(iter(found)) for name, found in values.items() if len(found) == 1
        }

    # %% why a try failed

    def explain_failure(
        self, *, step: Step, source: Source, causes: Sequence[Cause]
    ) -> list[Cause]:
        """
        Works out what caused what was seen, and which of the numbers to change so that
        it goes well.

        The failed try is kept too.
        """
        model = self._model(step=step)
        observed = self._seen_of_failure(
            model=model, step=step, source=source, causes=causes
        )
        if not observed:
            return []
        self._tell_decisions(model=model, step=step)
        noticed = "; ".join(each.because for each in causes)
        model.runs.add(self._run(observed=observed, source=source, noticed=noticed))
        self._noted.append(step)
        explained = [each for each in model.explain(**observed) if each.failures]
        if not explained or not explained[0].remedies:
            return []
        return self._causes_from(change=explained[0].remedies[0], step=step)

    def _seen_of_failure(
        self,
        *,
        model: CausalModel,
        step: Step,
        source: Source,
        causes: Sequence[Cause],
    ) -> dict[str, str]:
        """
        What is still in the hand that was to let go of it shows that the action was not
        over, so where the thing is now says nothing of how it turned out.

        :return: What the failure says of the variables.
        """
        signs = {
            name: value
            for each in causes
            for name, value in self._signs_of(model=model, cause=each).items()
        }
        is_held = any(
            result == Result(first="object", relation="is held by", second="hand")
            and holds
            for result, holds in shown_results(step, source).items()
        )
        if is_held and Happening.LET_GO in step.given.happens:
            return signs
        return self._observed(step=step, source=source) | signs

    @staticmethod
    def _signs_of(*, model: CausalModel, cause: Cause) -> Mapping[str, str]:
        """
        :return: What it says of the variables that a thing was lost or touched.
        """
        mishaps = {Trouble.LOST: Mishap.LOST, Trouble.TOUCHED: Mishap.TOUCHED}
        return model.signs.get(mishaps.get(cause.went_wrong.trouble), {})

    @staticmethod
    def _causes_from(*, change: Change, step: Step) -> list[Cause]:
        """
        :param change: What to do otherwise.
        :return: The decisions that it speaks against, with where to go from them.
        """
        found, before = [], change.before
        decisions = {**step.settings, **step.decisions}
        for name, value in change.settings.items():
            reading = before.model.readings.get(name)
            if reading is None:
                continue
            field_name = next(
                each
                for each in decisions
                if QuantityDecided.behind(field_name=each) is reading.scale.quantity
            )
            is_higher = reading.scale.intervals[value].least > reading.number
            because = [
                str(cause)
                for failure in before.failures
                for cause in before.causes_of(failure)
                if name in {each.variable.name for each in cause.facts}
            ]
            found.append(
                Cause(
                    decision=decisions[field_name],
                    went_wrong=WentWrong(trouble=Trouble.NOT_AS_WANTED),
                    rather=Rather.HIGHER if is_higher else Rather.LOWER,
                    because=because[0] if because else str(change),
                )
            )
        return found


# %% all of them


def all_five(
    world: World, context: str, keep: Path | str | None = None
) -> list[Expert]:
    """
    :param context: The sort of place that the world is, such as ``kitchen``.
    :param keep: A folder in which each system keeps what it finds out from a model, in
        a file of its own. Without one they forget it, ask again in the next run, and
        may then say something else.
    :return: The experts for the five systems.
    """

    def file_named(name: str) -> Path | None:
        """
        :return: The file for what a system finds out.
        """
        return None if keep is None else Path(keep) / f"{name}.json"

    schemas = ImageSchemas(
        learned=file_named("image schemas"), seen=file_named("image schemas seen")
    )
    return [
        FramesExpert(world=world, context=context, learned=file_named("frames")),
        PropertiesExpert(
            system=Properties(learned=file_named("properties")),
            seen=file_named("properties seen"),
        ),
        FlanaganExpert(
            system=SensorimotorSystem(
                learned=file_named("flanagan"),
                remembered=file_named("flanagan felt"),
                seen=file_named("flanagan seen"),
            )
        ),
        ImageSchemasExpert(system=schemas),
        CausesExpert(system=CausalSystem(learned=file_named("causes"))),
    ]
