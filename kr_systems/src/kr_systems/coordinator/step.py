"""
One step of a plan, from what it leaves open to what became of it::

    step.prepare()           # ask, ground, settle.  The robot stands still
    step.recheck()           # right before it moves
    ...                      # the robot moves, and nobody asks a model anything
    step.finish(...)         # hold it against what was written down before, and learn
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field

from kr_systems import NOT_KNOWN, Surprise
from typing_extensions import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from kr_systems.coordinator.deciding import AddingWay, ChoosingOption, FindingNumbers
from kr_systems.coordinator.exceptions import (
    NothingToGiveUp,
    OnlyInSimulation,
    OptionIsForbidden,
    StepIsOver,
)
from kr_systems.coordinator.experience import (
    FailedValue,
    KnownMeaning,
    KnownPlan,
    generalized,
)
from kr_systems.coordinator.experts import Expert, Wanted
from kr_systems.coordinator.guarding import Bound, Guard, KeepingToBounds, setting_of
from kr_systems.coordinator.judging import Ending, Judging
from kr_systems.coordinator.parts import (
    Decision,
    Expected,
    Fact,
    LookedUp,
    Measure,
    Measured,
    Open,
    OpenChoice,
    OpenNumber,
    OpenWay,
    Option,
    Picked,
    Question,
    Reading,
    Said,
    ShownReading,
    Source,
    Value,
    WorldQuestion,
)
from kr_systems.coordinator.precaution import Broken, TakingPrecaution
from kr_systems.coordinator.questions import (
    GapsOfStep,
    Unread,
    WhatIsMissing,
    WhatItMeans,
    WhatToAsk,
)
from kr_systems.coordinator.structure import (
    Amount,
    AskedOfWorld,
    Decided,
    Named,
    Nature,
    NumberTarget,
    OptionTarget,
    Part,
    Situation,
    Structure,
    Target,
    ToldByWorld,
    WayTarget,
    in_order,
    nature_told_by,
)
from kr_systems.coordinator.words import By, IfSystemBreaks, Requirement, Says

if TYPE_CHECKING:
    from kr_systems.coordinator.coordinator import Coordinator, Pending
    from kr_systems.coordinator.failing import Cause


# %% what is asked and answered on the way


@dataclass(kw_only=True, frozen=True)
class TopicOfSystem:
    """
    One sort of question to one system.
    """

    system: str
    """
    The name of the system.
    """

    topic: str
    """
    The name of the topic, as the system calls it.
    """


@dataclass(kw_only=True)
class Answers:
    """
    What a system said when it was asked.
    """

    said: list[Said]
    """
    The statements.
    """

    problem: str = ""
    """
    Why there is none, if there is none.
    """

    is_broken: bool = False
    """
    Whether the system broke.
    """


@dataclass(kw_only=True)
class QuestionToPut:
    """
    A question that will be put to a system.
    """

    topic: TopicOfSystem
    """
    What is asked, and whom.
    """

    field_name: str
    """
    The open field that it is asked for.
    """

    words: str
    """
    The question in words.
    """

    is_added: bool
    """
    Whether no model has asked for it.
    """


@dataclass(kw_only=True)
class PendingForExpert:
    """
    What a system wants to know, while a model is asked for it.
    """

    wanted: Wanted
    """
    The question.
    """

    pending: Pending
    """
    The answer that may still have to come.
    """


@dataclass(kw_only=True)
class PendingReading:
    """
    Statements of one system, while a model reads them.
    """

    unread: Unread
    """
    The statements, and what they are held against.
    """

    pending: Pending
    """
    The answer that may still have to come.
    """


# %% the step


@dataclass(eq=False, kw_only=True)
class Step:
    """
    One action of a plan that leaves something open.

    Everything in here is a fixed rule. Where a language model has a say, it is asked one
    of the five questions of :mod:`~kr_systems.coordinator.questions`.
    """

    coordinator: Coordinator = field(repr=False)
    """
    Whoever made the step.
    """

    name: str
    """
    The sort of step, such as ``PlaceAction``. What is learned is learned for this sort.
    """

    words: str
    """
    What is to be done, in a sentence.
    """

    things: Mapping[str, Any]
    """
    What takes part, by its role.
    """

    fields: Sequence[Open]
    """
    What the action leaves open.
    """

    measures: Sequence[Measure] = ()
    """
    What can be looked up in the world afterwards.
    """

    world_questions: Sequence[WorldQuestion] = ()
    """
    What a model can have looked up in the world if it would have to know it to choose.
    """

    given: Any = None
    """
    What the experts need to ask their systems. The coordinator does not look into it.
    """

    given_values: Sequence[Value] = ()
    """
    What the plan or the world says of a property besides the systems.
    """

    surprises: Sequence[Surprise] = ()
    """
    What was measured on the things, and is not as expected of their types.
    """

    names: Mapping[str, str] = field(default_factory=dict)
    """
    What the names that occur stand for in general, such as ``{"jar": "the thing that is
    moved"}``. Only notes, and the task, are written with it.
    """

    sort: Situation | None = None
    """
    What sort of step it is, as an object. Without one, it is made of the name and the
    things.
    """

    usual_expert: dict[str, str] = field(default_factory=dict, init=False)
    """
    Whose field each one is, by the names.
    """

    questions: list[Question] = field(default_factory=list, init=False)
    """
    What the systems were asked.
    """

    facts: list[Fact] = field(default_factory=list, init=False)
    """
    What the world was like when somebody last looked.
    """

    readings: list[Reading] = field(default_factory=list, init=False)
    """
    What the statements of the systems mean for this step.
    """

    expected: list[Expected] = field(default_factory=list, init=False)
    """
    What the step has to lead to.
    """

    decisions: dict[str, Decision] = field(default_factory=dict, init=False)
    """
    What holds now. Earlier ones are found from there, and in
    :attr:`~kr_systems.coordinator.coordinator.Coordinator.decisions`.
    """

    not_understood: list[Said] = field(default_factory=list, init=False)
    """
    What was said and nobody could read. Something of it may be a warning.
    """

    nothing_to_mind: dict[str, str] = field(default_factory=dict, init=False)
    """
    The numbers that nothing of what was said concerns, with the reason.
    """

    missing: list[str] = field(default_factory=list, init=False)
    """
    What would have to be known, and no system has said, nor is it a known question to
    the world.
    """

    looked_up: list[LookedUp] = field(default_factory=list, init=False)
    """
    What a model wanted to know of the world, with the answers.
    """

    values: list[Value] = field(default_factory=list, init=False)
    """
    What the properties of the things were taken to be before the step, by whom, and
    where that is from.
    """

    bounds: list[Bound] = field(default_factory=list, init=False)
    """
    What was worked out for the numbers and ways, also what is only written beside them.
    """

    settings: dict[str, Decision] = field(default_factory=dict, init=False)
    """
    By name, what was worked out for something that is no field of the action, such as
    how firmly the hand presses.
    """

    not_worked_out: dict[str, str] = field(default_factory=dict, init=False)
    """
    By sort of question, why a bound could not be worked out although one was asked for.
    """

    _broken_guards: list[Broken] = field(default_factory=list, init=False, repr=False)
    """
    What broke of it, as far as its bounds would have counted.
    """

    _is_settled: bool = field(default=False, init=False, repr=False)
    """
    Whether everything was decided once.
    """

    _is_left_unasked: bool = field(default=False, init=False, repr=False)
    """
    Whether nobody was asked anything, since the world allowed no option.
    """

    is_in_simulation: bool = False
    """
    Whether it is carried out in a simulation, where a try that fails costs little.
    """

    failed_now: list[FailedValue] = field(default_factory=list, init=False)
    """
    What was decided in this step and did not work in a try, the latest one last.
    """

    ending: Ending | None = field(default=None, init=False)
    """
    How it ended, once it is over.
    """

    known_for: dict[str, tuple[Structure, ...]] = field(
        default_factory=dict, init=False
    )
    """
    By system, the answer to what it wanted to know, see
    :meth:`~kr_systems.coordinator.experts.Expert.wants_to_know`.
    """

    _for_the_experts: dict[str, PendingForExpert] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    By system, what a model is being asked for it.
    """

    _read_now: set[int] = field(default_factory=set, init=False, repr=False)
    """
    The statements that a model has read for this very step.
    """

    _meanings: dict[tuple[int, str], KnownMeaning] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was read for this very step, by the statement and what it is held against.
    """

    _targets: dict[tuple[str, str | None], Target | None] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What the options, numbers and ways are as objects, as long as :attr:`facts` are the
    same.
    """

    _facts_of_targets: list[Fact] | None = field(default=None, init=False, repr=False)
    """
    The facts that the targets were made with.
    """

    # %% looking things up

    @property
    def experts(self) -> Sequence[Expert]:
        """
        The systems that can be asked.
        """
        return self.coordinator.experts

    @property
    def options(self) -> list[Option]:
        """
        The options of all fields together.
        """
        return [
            option
            for each in self.fields
            if isinstance(each, OpenChoice)
            for option in each.options
        ]

    @property
    def said(self) -> list[Said]:
        """
        Everything that the systems said, each statement once.
        """
        answers = (answer for each in self.questions for answer in each.answers)
        return [*{id(answer): answer for answer in answers}.values()]

    @property
    def facts_by_label(self) -> dict[str, Fact]:
        """
        The facts by the labels under which a model can name them.
        """
        return {f"w{number}": each for number, each in enumerate(self.facts, 1)}

    @property
    def said_by_label(self) -> dict[str, Said]:
        """
        The statements by the labels under which a model can name them.
        """
        return {f"s{number}": each for number, each in enumerate(self.said, 1)}

    @property
    def looked_up_by_label(self) -> dict[str, LookedUp]:
        """
        What was looked up in the world besides, by the labels under which a model can
        name it.
        """
        return {f"l{number}": each for number, each in enumerate(self.looked_up, 1)}

    @property
    def went_wrong(self) -> list[str]:
        """
        What earlier steps of this sort ended in although everything that was said held.
        """
        return self.coordinator.went_wrong(step_name=self.name)

    @property
    def situation(self) -> str:
        """
        A key that is the same for the same things in the same world.
        """
        things = (f"{role}: {thing}" for role, thing in self.things.items())
        written = "\n".join([*things, *map(str, self.facts)])
        return hashlib.sha256(written.encode()).hexdigest()[:16]

    @property
    def unread_because(self) -> str:
        """
        The reason for deciding nothing if something was said that nobody could read.
        """
        systems = dict.fromkeys(each.expert.name for each in self.not_understood)
        return (
            f"nobody could read what {', '.join(systems)} said, and it may be a warning"
        )

    def sort_of_question(self, *, field_name: str) -> str:
        """
        :return: The sort of question that a field is, for which trust is learned.
        """
        return f"{field_name} of {self.name}"

    @property
    def shown_readings(self) -> list[ShownReading]:
        """
        What spoke for or against what was then done, as far as it can be told by now
        whether it was right.
        """
        is_met = {
            each.measure.name: each.is_met
            for each in self.expected
            if each.is_met is not NOT_KNOWN
        }
        decided = (each.chosen for each in self.decisions.values())
        chosen = {each.name for each in decided if each is not None}
        return [
            ShownReading(reading=each, is_met=is_met[each.would_show])
            for each in self.readings
            if each.about in chosen
            and each.says is not Says.TAKE_CARE
            and each.would_show in is_met
        ]

    @property
    def is_ready(self) -> bool:
        """
        Whether everything that was open is decided. Otherwise the robot must not begin.
        """
        if self.holds_still_because:
            return False
        decisions = (self.decisions.get(each.name) for each in self.to_decide)
        return all(
            each is not None and each.is_made
            for each in (*decisions, *self.settings.values())
        )

    # %% what broke

    @property
    def broken(self) -> list[Broken]:
        """
        The systems that broke and could have warned, or bounded something.
        """
        warning = {
            TopicOfSystem(system=each.expert.name, topic=each.topic): each
            for each in self._warnings_asked
            if each.is_broken
        }
        return [
            *(
                Broken(
                    step=self,
                    system=key.system,
                    topic=key.topic,
                    problem=each.problem,
                    concerned=self.field_names,
                )
                for key, each in warning.items()
            ),
            *self._broken_guards,
        ]

    @property
    def holds_still_because(self) -> str:
        """
        What broke, if the robot is not to go on then; empty if it may.
        """
        if self.coordinator.if_a_system_breaks is IfSystemBreaks.GO_ON_CAREFULLY:
            return ""
        return "; ".join(map(str, self.broken))

    @property
    def unsure_of(self) -> dict[str, str]:
        """
        By name, what nobody has set because a system broke, such as how firmly the hand
        presses, with the reason.
        """
        settled = {*self.field_names, *self.settings}
        return {
            name: str(each)
            for each in self.broken
            for name in each.concerned
            if name not in settled
        }

    @property
    def _warnings_asked(self) -> list[Question]:
        """
        The questions that a warning can come back to.
        """
        return [
            each
            for each in self.questions
            if each.expert.topic_named(name=each.topic).warns
        ]

    @property
    def without_help(self) -> list[Said]:
        """
        What was warned of, and nothing that is open here can do anything about.

        It is not decided away, but written down, since it shows which help is missing.
        """
        warned = {
            id(each): each
            for question in self._warnings_asked
            for each in question.answers
        }
        concerned = {id(each.said) for each in self.readings}
        concerned |= {id(each) for each in self.not_understood}
        return [each for key, each in warned.items() if key not in concerned]

    # %% what is open

    @property
    def field_names(self) -> list[str]:
        """
        The names of everything that is open, also of the numbers that a way needs.
        """
        return [
            *dict.fromkeys(each.name for each in (*self.fields, *self.numbers)),
        ]

    @property
    def option_names(self) -> list[str]:
        """
        The names of all options, in their order.
        """
        return [each.name for each in self.options]

    @property
    def numbers(self) -> list[OpenNumber]:
        """
        All numbers that could be needed, also those of ways that may not be added.
        """
        found: list[OpenNumber] = []
        for each in self.fields:
            if isinstance(each, OpenNumber):
                found.append(each)
            elif isinstance(each, OpenWay):
                found += each.numbers
        return found

    @property
    def ways(self) -> list[OpenWay]:
        """
        The ways of doing it that can be added.
        """
        return [each for each in self.fields if isinstance(each, OpenWay)]

    @property
    def targets(self) -> list[str]:
        """
        The names of everything that a statement can mean something for.
        """
        manners = (each.name for each in (*self.numbers, *self.ways))
        return [*self.option_names, *manners]

    @property
    def to_decide(self) -> list[Open]:
        """
        Everything that is open, without the numbers of ways that are not added.
        """
        left_out = {
            number.name
            for way in self.ways
            if way.name not in self.decisions or not self.decisions[way.name].is_added
            for number in way.numbers
        }
        return [
            *(each for each in self.fields if not isinstance(each, OpenNumber)),
            *(each for each in self.numbers if each.name not in left_out),
        ]

    def open_field(self, *, name: str) -> Open:
        """
        :return: The field or number with a name.
        """
        return next(each for each in (*self.fields, *self.numbers) if each.name == name)

    def possible_targets(self, *, said: Said) -> list[str]:
        """
        :return: The names of what a statement can mean something for.
        """
        options = self.option_names if said.is_whatever_is_taken else ()
        return [each for each in self.targets if each not in options]

    def readable_names(self, *, field_name: str) -> list[str]:
        """
        :return: What a reading can be about if it is about a field.
        """
        found = self.open_field(name=field_name)
        if isinstance(found, OpenChoice):
            return [each.name for each in found.options]
        return [found.name]

    # %% as objects, for what is kept

    def generalize(self, *, text: str) -> str:
        """
        :return: A text with roles in the place of names.
        """
        return generalized(text=text, names=self.names)

    @functools.cached_property
    def sort_of_step(self) -> Situation:
        """
        Whatever is known of one step is only used for others of which this is the same.
        """
        failures = {
            each.failure.key: each.failure
            for each in self.coordinator.known_failures(step_name=self.name)
        }
        return dataclasses.replace(
            self.sort or self._sort_from_things(),
            went_wrong_before=in_order(failures.values()),
        )

    @property
    def nature(self) -> Nature | None:
        """
        What the systems say of the things that take part.

        None if there is a thing of which nobody has said anything. Nobody can tell then
        what it is like, and it must not pass for harmless.
        """
        said = [
            each.what
            for each in self.said
            if each.what is not None and each.says is None
        ]
        return nature_told_by(said=said, things=self.sort_of_step.things)

    def _sort_from_things(self) -> Situation:
        """
        :return: The sort of step, by the name and the things.
        """
        parts = [
            Part(role=role, kind=self.names.get(str(each), str(each)))
            for role, each in self.things.items()
        ]
        return Situation(
            action=self.name,
            parts_in_it=in_order(parts),
            task=self.generalize(text=self.words),
        )

    @property
    def open_measures(self) -> list[Measure]:
        """
        What can be looked up afterwards and nobody can tell yet how it has to be.
        """
        return [each for each in self.measures if each.wanted is None]

    def measured_result(self, *, measure_name: str) -> Structure:
        """
        :return: What a measure looks up, as an object.
        """
        measure = next(each for each in self.measures if each.name == measure_name)
        return measure.what or Named(name=self.generalize(text=measure_name))

    def target_named(self, *, name: str, among: Open | None = None) -> Target | None:
        """
        :param among: The only field to look in. Without one, it is any.
        :return: What has a name, as an object. An option is what it is and what the
            world says of it, whatever it is called; none if somebody said something of
            it that has no structure.
        """
        if self._facts_of_targets is not self.facts:
            self._facts_of_targets, self._targets = self.facts, {}
        key = name, None if among is None else among.name
        if key not in self._targets:
            self._targets[key] = self._make_target(name=name, among=among)
        return self._targets[key]

    def _make_target(self, *, name: str, among: Open | None) -> Target | None:
        """
        :return: The object for :meth:`target_named`.
        """
        for each in self.fields if among is None else [among]:
            if not isinstance(each, OpenChoice):
                continue
            for option in each.options:
                if option.name == name:
                    return self._make_option_target(option=option, field_name=each.name)
        for number in self.numbers:
            if number.name == name:
                return NumberTarget(
                    field=name,
                    unit=number.unit,
                    low=number.low,
                    high=number.high,
                    usual=number.usual,
                )
        for way in self.ways:
            if way.name == name:
                return WayTarget(
                    field=name, needs=tuple(each.name for each in way.numbers)
                )
        return Target(field=name)

    def _make_option_target(
        self, *, option: Option, field_name: str
    ) -> OptionTarget | None:
        """
        :return: An option as an object; none if a fact about it has no structure.
        """
        facts = [
            fact.to_structure() for fact in self.facts if fact.option == option.name
        ]
        if None in facts:
            return None
        return OptionTarget(
            field=field_name,
            kind=option.sort or option.name,
            built_in=option.built_in,
            facts=in_order(facts),
        )

    def decided_structure(self, *, decision: Decision) -> Decided:
        """
        :return: What was decided, as an object.
        """
        if decision.number is not None:
            amount = Amount(value=decision.number)
            return Decided(field=decision.field, took="a number", amount=amount)
        chosen = decision.chosen
        took = str(decision.value) if chosen is None else chosen.sort or chosen.name
        return Decided(field=decision.field, took=took)

    # %% asking, before the robot moves

    def prepare(self) -> bool:
        """
        Asks, grounds and settles. If the world allows none of the options, nobody is
        asked, since nothing that is said could change that.

        :return: Whether the robot can begin.
        """
        self.ground()  # what is said can only be read together with the facts
        self._is_left_unasked = self._is_nothing_possible
        if self._is_left_unasked:
            self._settle_choices()
            return False
        self.ask()
        self.ground()
        self.settle()
        return self.is_ready

    @property
    def _is_nothing_possible(self) -> bool:
        """
        Whether the world rules out every option of something that has to be chosen.
        """
        ruled_out = {each.option for each in self.facts if each.rules_out}
        return any(
            {option.name for option in each.options} <= ruled_out
            for each in self.fields
            if isinstance(each, OpenChoice) and each.options
        )

    def ground(self) -> list[Fact]:
        """
        Looks at the world.

        :return: What every option needs, as it is now.
        """
        self.facts = [fact for option in self.options for fact in option.look()]
        return self.facts

    def ask(self) -> None:
        """
        Finds out what to ask whom, writes down what the step has to lead to, and asks
        the systems. How that was done in a similar step is used again.
        """
        self._ask_for_the_experts()
        answers: dict[TopicOfSystem, Answers] = {}
        plan = self.coordinator.experience.plan(step=self)
        if plan is None:
            plan = self._make_plan(answers=answers)
        else:
            self._ask_what_is_missing()
        if plan is None:
            self.expected = self._expected_of_the_action()
            questions = self._every_question()
        else:
            self._expect(plan=plan)
            questions = self._planned_questions(plan=plan)
        for each in questions:
            expert = self.coordinator.expert_named(name=each.topic.system)
            if each.topic not in answers:
                answers[each.topic] = self._ask_expert(
                    expert=expert, topic=each.topic.topic
                )
            self.questions.append(
                Question(
                    expert=expert,
                    topic=each.topic.topic,
                    field=each.field_name,
                    words=each.words,
                    is_added=each.is_added,
                    answers=answers[each.topic].said,
                    problem=answers[each.topic].problem,
                    is_broken=answers[each.topic].is_broken,
                )
            )
        self._ask_for_the_experts()  # once they were asked, some know what they did not

    # %% looking up what a model wants to know

    def questions_about(self, *, left: Sequence[Option]) -> list[WorldQuestion]:
        """
        :param left: The options that can still be taken.
        :return: The known questions to the world, each with those of them and of what
            takes part that it can be asked of and was not asked of yet.
        """
        possible = {*self.things, *(each.name for each in left)}
        asked = {each.picked for each in self.looked_up}
        found = []
        for each in self.world_questions:
            about = [
                name
                for name in each.about
                if name in possible
                and Picked(question_name=each.name, about=name) not in asked
            ]
            if about:
                found.append(dataclasses.replace(each, about=about))
        return found

    def asked_of_world(self, *, picked: Picked) -> AskedOfWorld | None:
        """
        :return: A question that was picked as an object, by which it is found again in
            other words and for other things; none if what it is about has no structure.
        """
        question = self._world_question(picked=picked)
        is_option = picked.about in self.option_names
        about = (
            self.target_named(name=picked.about)
            if is_option
            else Named(name=picked.about)
        )
        if about is None:
            return None
        return AskedOfWorld(answered_by=question.answered_by, about=about)

    def _world_question(self, *, picked: Picked) -> WorldQuestion:
        """
        :return: The question that was picked.
        """
        return next(
            each for each in self.world_questions if each.name == picked.question_name
        )

    def look_up(
        self, *, picked: Iterable[Picked], said_by: str | None
    ) -> dict[str, Fact]:
        """
        Asks the world what a model has picked.

        :param said_by: The model that has picked it.
        :return: The answers by their labels.
        """
        new = [self._look_up_one(picked=each, said_by=said_by) for each in picked]
        self.looked_up += new
        return {
            label: each.fact
            for label, each in self.looked_up_by_label.items()
            if each in new
        }

    def _look_up_one(self, *, picked: Picked, said_by: str | None) -> LookedUp:
        """
        :return: What the world says to one question now.
        """
        fact = self._world_question(picked=picked).look(picked.about)
        fact.option = picked.about if picked.about in self.option_names else None
        asked = self.asked_of_world(picked=picked)
        has_structure = fact.what is not None or fact.holds is NOT_KNOWN
        fact.what = (
            ToldByWorld(asked=asked, answer=fact.what)
            if asked is not None and has_structure
            else None
        )
        return LookedUp(picked=picked, said_by=said_by, fact=fact)

    def _look_up_again(self) -> list[Fact]:
        """
        Looks once more at what was looked up.

        :return: The earlier answers that are not right any more.
        """
        outdated = []
        for number, before in enumerate(self.looked_up):
            now = self._look_up_one(picked=before.picked, said_by=before.said_by)
            if now.fact.content != before.fact.content:
                self.looked_up[number] = now
                outdated.append(before.fact)
        return outdated

    # %% planning whom to ask

    def _make_plan(self, *, answers: dict[TopicOfSystem, Answers]) -> KnownPlan | None:
        """
        Has a model plan whom to ask what. What the systems will be asked in any case is
        read in the meantime.

        :param answers: Where what the systems have said meanwhile is added.
        :return: The plan; none if nobody could say.
        """
        pending = self.coordinator.start(contract=WhatToAsk(), about=self)
        reading: list[PendingReading] = []
        if pending.is_asked:
            answers |= self._answers_beforehand()
            said = [each for some in answers.values() for each in some.said]
            reading = self._start_reading(said=said)
        planned = pending.result()
        plan = None
        if planned is not None:
            plan = self.coordinator.experience.keep_plan(
                step=self, plan=planned, model=self.coordinator.model_name
            )
        self._keep_read(started=reading)
        return plan

    def _ask_what_is_missing(self) -> None:
        """
        Has a model say what nobody had thought of, once for whatever did not come out
        in such steps and could not be explained. Nothing else is asked anew.
        """
        if self.coordinator.is_moving:
            return
        experience = self.coordinator.experience
        still_open = {
            each.result: each for each in experience.gaps_of(step=self) if each.is_open
        }
        results = {
            each.name: self.measured_result(measure_name=each.name)
            for each in self.open_measures
        }
        gaps = {
            name: still_open[result]
            for name, result in results.items()
            if result in still_open
        }
        if not gaps:
            return
        about = GapsOfStep(step=self, gaps=gaps)
        answer = self.coordinator.put(contract=WhatIsMissing(), about=about)
        if answer is not None:
            experience.answer_gaps(
                step=self,
                gaps=gaps,
                answer=answer,
                model=self.coordinator.model_name,
            )

    def _every_question(self) -> list[QuestionToPut]:
        """
        :return: Everything that can be asked, for when nobody could say whom to ask.
            Then nobody is the expert either.
        """
        return [
            QuestionToPut(
                topic=TopicOfSystem(system=expert.name, topic=topic.name),
                field_name=each.name,
                words=topic.words,
                is_added=True,
            )
            for expert in self.experts
            for topic in expert.topics
            for each in self.fields
        ]

    def _planned_questions(self, *, plan: KnownPlan) -> list[QuestionToPut]:
        """
        :return: What is to be asked by a plan, and all warnings, which are not left to
            the model.
        """
        planned = [
            QuestionToPut(
                topic=TopicOfSystem(system=each.system, topic=each.topic),
                field_name=each.field,
                words=each.question,
                is_added=False,
            )
            for each in plan.to_ask
        ]
        planned += [
            QuestionToPut(
                topic=TopicOfSystem(system=each.system, topic=each.topic),
                field_name=each.field,
                words=each.question,
                is_added=False,
            )
            for gap in self.coordinator.experience.gaps_of(step=self)
            for each in gap.to_ask
        ]
        asked = {each.topic for each in planned}
        warnings = [
            QuestionToPut(
                topic=TopicOfSystem(system=expert.name, topic=topic.name),
                field_name=self.fields[0].name,
                words=topic.words,
                is_added=True,
            )
            for expert in self.experts
            for topic in expert.topics
            if topic.warns
        ]
        return [*planned, *(each for each in warnings if each.topic not in asked)]

    def _expect(self, *, plan: KnownPlan) -> None:
        """
        Writes down whose field each one is, and what the step has to lead to.
        """
        self.usual_expert = {each.field: each.system for each in plan.experts}
        measures = {
            self.measured_result(measure_name=each.name): each for each in self.measures
        }
        known_better = {
            each.result: each.has_to_be
            for each in self.coordinator.experience.gaps_of(step=self)
            if each.said_by is not None
        }
        required = {
            each.result: known_better.get(each.result, each.has_to_be)
            for each in plan.afterwards
        }
        self.expected = [
            Expected(
                measure=measures[each.result],
                wanted=required[each.result] == Requirement.SO,
                because=each.because,
                said_by=plan.said_by,
            )
            for each in plan.afterwards
            if required[each.result] != Requirement.EITHER_WAY
            and measures[each.result].wanted is None
        ] + self._expected_of_the_action()

    def _expected_of_the_action(self) -> list[Expected]:
        """
        :return: What has to be so afterwards since the action is what it is.
        """
        return [
            Expected(
                measure=each,
                wanted=each.wanted,
                because="it follows from what happens to it in the action",
            )
            for each in self.measures
            if each.wanted is not None
        ]

    def _ask_for_the_experts(self) -> None:
        """
        Finds out what the systems want to know so that they can learn from the step.
        """
        for expert in self.experts:
            if expert.name in self.known_for or expert.name in self._for_the_experts:
                continue
            wanted = expert.wants_to_know(step=self)
            if wanted is None:
                continue
            known = self.coordinator.experience.answer(
                system=expert.name, asked=wanted.asked
            )
            if known is not None:
                self.known_for[expert.name] = known
                continue
            pending = self.coordinator.start(
                contract=wanted.contract, about=wanted.about
            )
            self._for_the_experts[expert.name] = PendingForExpert(
                wanted=wanted, pending=pending
            )

    def _answers_beforehand(self) -> dict[TopicOfSystem, Answers]:
        """
        :return: The answers to what will be asked whatever the plan says, since it can
            warn, and to what costs nothing to ask.
        """
        found = {}
        for expert in self.experts:
            for topic in expert.topics:
                key = TopicOfSystem(system=expert.name, topic=topic.name)
                if topic.warns:
                    found[key] = self._ask_expert(expert=expert, topic=topic.name)
                    continue
                if not expert.answers_at_once:
                    continue
                answers = self._ask_expert(
                    expert=expert, topic=topic.name, is_model_lent=False
                )
                if answers.said:
                    found[key] = answers
        return found

    def _ask_expert(
        self, *, expert: Expert, topic: str, is_model_lent: bool = True
    ) -> Answers:
        """
        Asks one system. That it knows nothing, or breaks, keeps nobody else from
        answering.

        :param is_model_lent: Whether it can ask a model for what it does not know.
        :return: What it says, or why it says nothing.
        """
        lending = (
            self.coordinator.lending_the_model_to(expert=expert)
            if is_model_lent
            else contextlib.nullcontext()
        )
        try:
            with lending:
                said = expert.answer(topic=topic, step=self)
        except Exception as error:  # noqa: BLE001  whatever it is, it is that system's
            problem = f"{type(error).__name__}: {error}"
            return Answers(said=[], problem=problem, is_broken=True)
        return Answers(said=said, problem="" if said else "it has nothing to say")

    # %% reading what was said

    def _read(self) -> None:
        """
        Finds out what the statements mean. Only what is not known from earlier steps is
        read by a model, for each system by itself and all at the same time.
        """
        targets = {*self.targets}
        self.readings = [
            Reading(
                said=each,
                about=each.option,
                says=each.says,
                because="it says so itself",
            )
            for each in self.said
            if each.says is not None and each.option in targets
        ]
        unread = [each for each in self.said if each.says is None]
        self._keep_read(started=self._start_reading(said=unread))
        self.not_understood = []
        for each in unread:
            self._add_readings(said=each)
        self._note_what_needs_no_care()

    def _add_readings(self, *, said: Said) -> None:
        """
        Adds what a statement means for each of its targets, or notes that nobody could
        read it.
        """
        meanings = {
            name: self._meaning(said=said, about=name)
            for name in self.possible_targets(said=said)
        }
        if None in meanings.values():
            self.not_understood.append(said)
            return
        measures = {
            self.measured_result(measure_name=each.name): each.name
            for each in self.measures
        }
        self.readings += [
            Reading(
                said=said,
                about=name,
                says=meaning.says,
                cannot_be_undone=meaning.cannot_be_undone,
                is_certain=meaning.is_certain,
                would_show=measures.get(meaning.would_show),
                because=meaning.because,
                said_by=meaning.said_by,
                is_known=id(said) not in self._read_now,
            )
            for name, meaning in meanings.items()
            if meaning.says is not None
        ]

    def _note_what_needs_no_care(self) -> None:
        """
        Notes for which numbers and ways nothing has to be minded, and why.
        """
        self.nothing_to_mind = {}
        concerned = {each.about for each in self.readings}
        for each in (*self.numbers, *self.ways):
            reasons = [
                found.because
                for found in self.coordinator.experience.nothing_to_mind(
                    step=self, about=each.name
                )
            ]
            if each.name not in concerned and reasons:
                self.nothing_to_mind[each.name] = "; ".join(reasons)

    def _meaning(self, *, said: Said, about: str) -> KnownMeaning | None:
        """
        :return: What was read just now, or in an earlier step.
        """
        read_now = self._meanings.get((id(said), about))
        return read_now or self.coordinator.experience.meaning(
            step=self, said=said, about=about
        )

    def _has_to_be_read(self, *, said: Said, about: str) -> bool:
        """
        If nobody can read a warning once more, what was read before still counts.

        :return: Whether nobody has read a statement, or it is a warning that was read
            when something else counted as damage.
        """
        known = self._meaning(said=said, about=about)
        if known is None:
            return True
        return (
            known.counted_as_damage != self.coordinator.counts_as_damage
            and known.says in (Says.AGAINST, Says.TAKE_CARE)
            and not known.cannot_be_undone
        )

    def _start_reading(self, *, said: Sequence[Said]) -> list[PendingReading]:
        """
        Has what nobody has read yet read by a model, without waiting for it.
        """
        started = []
        for expert in self.experts:
            missing: defaultdict[int, set[str]] = defaultdict(set)
            for each in said:
                if each.expert is not expert or each.says is not None:
                    continue
                for name in self.possible_targets(said=each):
                    if self._has_to_be_read(said=each, about=name):
                        missing[id(each)].add(name)
            if not missing:
                continue
            new = [each for each in said if id(each) in missing]
            wanted = set().union(*missing.values())
            unread = Unread(
                step=self,
                said={f"s{number}": each for number, each in enumerate(new, 1)},
                targets=[each for each in self.targets if each in wanted],
                whose=expert.name,
            )
            pending = self.coordinator.start(contract=WhatItMeans(), about=unread)
            started.append(PendingReading(unread=unread, pending=pending))
        return started

    def _keep_read(self, *, started: Iterable[PendingReading]) -> None:
        """
        Waits for the answers and keeps them.
        """
        for each in started:
            answer = each.pending.result()
            if answer is None:
                continue
            read = WhatItMeans().read(each.unread, answer)
            self._meanings |= self.coordinator.experience.keep_meanings(
                step=self,
                said=each.unread.said.values(),
                targets=each.unread.targets,
                readings=read.readings,
                free=read.nothing_to_mind,
                system=each.unread.whose,
                model=self.coordinator.model_name,
            )
            self._read_now |= {id(said) for said in each.unread.said.values()}

    # %% settling

    def settle(self) -> None:
        """
        Decides everything that is open: by the world, warnings, the expert, and only
        then reasoning.
        """
        self._keep_what_the_experts_wanted()
        self._look_up_values()
        self._read()
        self._work_out_bounds()
        self._settle_choices()
        self._settle_manners()
        self._is_settled = True

    def _settle_choices(self) -> None:
        """
        Decides which option is taken for everything that has to be chosen.
        """
        self.decisions = {}
        for each in self.fields:
            if isinstance(each, OpenChoice):
                self._take(decision=ChoosingOption(step=self, open_field=each).decide())

    def _look_up_values(self) -> None:
        """
        Has every system say what the things are like.
        """
        found = (
            each for expert in self.experts for each in self._ask_values(expert=expert)
        )
        self.values = [*found, *self.given_values]

    def _settle_manners(self) -> None:
        """
        Decides how it is done: what is no field of the action, the ways and the
        numbers.
        """
        settings = (setting_of(bound=each, step=self) for each in self.bounds)
        self.settings = {
            each.field: self._take_precaution(decision=each)
            for each in settings
            if each is not None
        }
        self.coordinator.decisions += self.settings.values()
        for each in self.ways:
            decision = AddingWay(step=self, open_field=each).decide()
            self._take(decision=self._keep_to_bounds(decision=decision))
        numbers = [each for each in self.to_decide if isinstance(each, OpenNumber)]
        for decision in FindingNumbers(step=self, numbers=numbers).decide():
            self._take(decision=self._keep_to_bounds(decision=decision))
        needed = {each.name for each in self.to_decide}
        self.decisions = {
            name: each for name, each in self.decisions.items() if name in needed
        }

    def _work_out_bounds(self) -> None:
        """
        Has the bounds worked out for everything that is open. What was worked out
        before still counts for a system that breaks now.
        """
        before = self.bounds
        self.bounds, self.not_worked_out, self._broken_guards = [], {}, []
        for guard in self.coordinator.guards:
            for topic in guard.topics:
                self.bounds += self._ask_guard(guard=guard, topic=topic)
                if topic in self.not_worked_out:
                    self.bounds += [
                        each
                        for each in before
                        if each.guard is guard and each.topic == topic
                    ]

    def _ask_guard(self, *, guard: Guard, topic: str) -> list[Bound]:
        """
        If a system breaks, that is noted, and the rest goes on without its bounds.

        :return: What one system works out for one sort of question.
        """
        try:
            with self.coordinator.lending_the_model_to(expert=guard):
                return guard.bounds(topic=topic, step=self)
        except Exception as error:  # noqa: BLE001  whatever it is, it is that system's
            problem = f"{type(error).__name__}: {error}"
            self.not_worked_out[topic] = problem
            if topic in guard.switched_on:
                self._broken_guards.append(
                    Broken(
                        step=self,
                        system=guard.name,
                        topic=topic,
                        problem=problem,
                        concerned=guard.concerned_by(topic=topic, step=self),
                    )
                )
            return []

    def _take_precaution(self, *, decision: Decision) -> Decision:
        """
        :return: The decision, as careful as can be if a system broke that could have
            said something for it.
        """
        fields = (*self.fields, *self.numbers)
        open_field = next(
            (each for each in fields if each.name == decision.field), None
        )
        return TakingPrecaution(
            decision=decision, open_field=open_field, broken=self.broken
        ).decide()

    def _keep_to_bounds(self, *, decision: Decision) -> Decision:
        """
        :return: The decision for a number or a way, made more careful if a bound asks
            for that.
        """
        bounds = [each for each in self.bounds if each.about == decision.field]
        number = next(
            (each for each in self.numbers if each.name == decision.field), None
        )
        return KeepingToBounds(
            decision=decision,
            bounds=bounds,
            lowest=None if number is None else number.low,
            highest=None if number is None else number.high,
        ).decide()

    def _keep_what_the_experts_wanted(self) -> None:
        """
        Waits for the answers to what the systems wanted to know, and keeps them.
        """
        for system, each in self._for_the_experts.items():
            answer = each.pending.result()
            if answer is None:
                continue
            self.known_for[system] = each.wanted.read_structures(answer)
            self.coordinator.experience.keep_answer(
                system=system,
                asked=each.wanted.asked,
                answer=self.known_for[system],
                model=self.coordinator.model_name,
            )

    def _ask_values(self, *, expert: Expert) -> list[Value]:
        """
        :return: What a system takes the properties of the things to be; nothing if it
            breaks, since that is only for finding out later who was right.
        """
        try:
            return expert.values(step=self)
        except Exception:  # noqa: BLE001  whatever it is, it is that system's
            return []

    def reliable_value(self, *, property_name: str) -> Value | None:
        """
        Finds what to go by for a property of the thing that the step is about.

        If two sources say something different, whoever was right more often about such
        things counts, and the first of them as long as nobody was.

        :return: The value; none if nobody knows one, or whoever does has been wrong too
            often.
        """
        said = [
            each
            for each in self.values
            if each.property_name == property_name
            and each.value is not None
            and self.coordinator.is_reliable(value=each)
        ]
        if not said:
            return None
        order = self.coordinator.trust.order_of_systems(
            names=[*dict.fromkeys(each.source for each in said)],
            usual=said[0].source,
            sort=said[0].sort_of_question,
        )
        chosen = min(said, key=lambda each: order.index(each.source))
        for each in said:
            if each.source == chosen.source or each.agrees_with(measured=chosen.value):
                continue
            self.coordinator.note_clash(
                step=self,
                sort=said[0].sort_of_question,
                followed=chosen.source,
                other=each.source,
                chosen=str(chosen.value),
                instead=str(each.value),
                situation=self.situation,
            )
        return chosen

    def _take(self, *, decision: Decision) -> Decision:
        """
        Lets a decision hold from now on, made more careful if nobody could warn.
        """
        decision = self._take_precaution(decision=decision)
        self.decisions[decision.field] = decision
        self.coordinator.decisions.append(decision)
        return decision

    # %% when something is otherwise than thought

    def did_not_work(self, *, option: Option, why: str) -> None:
        """
        Notes that one try of an option failed, such as one spot on a shelf. The option
        stays, since another spot may do.
        """
        option.failed.append(why)

    def next_best(self, *, field_name: str) -> Decision:
        """
        Settles a field anew among the other options, once everything of the option that
        was chosen has been tried.

        :raises NothingToGiveUp: If nothing was chosen.
        """
        before = self.decisions[field_name]
        if before.chosen is None:
            raise NothingToGiveUp(field_name=field_name)
        before.chosen.is_used_up = True
        return self._choose_anew(field_name=field_name, earlier=before)

    def _choose_anew(self, *, field_name: str, earlier: Decision | None) -> Decision:
        """
        :param earlier: What was decided before.
        :return: The decision that replaces it.
        """
        choosing = ChoosingOption(
            step=self, open_field=self.open_field(name=field_name), earlier=earlier
        )
        return self._take(decision=choosing.decide())

    def recheck(self) -> list[Fact]:
        """
        Looks at the world once more, right before the robot moves. If something is not
        as it was when it was decided, it is decided anew. The same goes for what the
        systems warn of, and for the bounds that were worked out. If nobody was asked
        because nothing was possible, that is made up for.

        :return: The facts that have changed.
        """
        before = {each.content for each in self.facts}
        now = [fact for option in self.options for fact in option.look()]
        changed = [each for each in now if each.content not in before]
        if changed:
            self.facts = now
        if self._is_left_unasked:
            if changed:
                self.prepare()
            return changed
        outdated = self._look_up_again()
        is_warned_anew = self._is_settled and self._ask_for_warnings_again()
        is_bounded_anew = self._is_settled and self._work_out_bounds_again()
        for each in self.fields:
            if not isinstance(each, OpenChoice):
                continue
            decision = self.decisions.get(each.name)
            if not is_warned_anew and self._is_still_right(
                decision=decision, changed=changed, outdated=outdated
            ):
                continue
            self._choose_anew(field_name=each.name, earlier=decision)
        if is_warned_anew or is_bounded_anew:
            self._look_up_values()
            self._settle_manners()
        return changed

    def _ask_for_warnings_again(self) -> bool:
        """
        Asks every system once more that can warn. If one breaks only now, what it said
        before still counts.

        :return: Whether anything is said otherwise than before, or a system broke or
            works again.
        """
        by_topic: defaultdict[TopicOfSystem, list[Question]] = defaultdict(list)
        for each in self._warnings_asked:
            key = TopicOfSystem(system=each.expert.name, topic=each.topic)
            by_topic[key].append(each)
        is_new = False
        for key, questions in by_topic.items():
            before = questions[0]
            now = self._ask_expert(expert=before.expert, topic=key.topic)
            said = before.answers if now.is_broken else now.said
            is_same = [each.content for each in said] == [
                each.content for each in before.answers
            ]
            if is_same and now.is_broken == before.is_broken:
                continue
            is_new = True
            for each in questions:
                each.answers, each.problem = said, now.problem
                each.is_broken = now.is_broken
        if is_new:
            self._read()
        return is_new

    def _work_out_bounds_again(self) -> bool:
        """
        :return: Whether a bound is another one than before, or a system broke or works
            again.
        """
        before, broke_before = self.bounds, {*self.not_worked_out}
        self._work_out_bounds()
        is_same = [each.content for each in self.bounds] == [
            each.content for each in before
        ]
        if is_same and broke_before == {*self.not_worked_out}:
            self.bounds = before  # what was decided rests on these
            return False
        return True

    @staticmethod
    def _is_still_right(
        *,
        decision: Decision | None,
        changed: Sequence[Fact],
        outdated: Sequence[Fact],
    ) -> bool:
        """
        :param changed: The facts that are not as they were when it was decided.
        :param outdated: The answers to what a model wanted to know that are not right
            any more. They only matter to what rests on them.
        :return: Whether a decision holds although the world has changed.
        """
        if decision is not None and any(each in outdated for each in decision.rests_on):
            return False
        return not changed or (
            decision is not None and decision.has_only_become_possible(changed=changed)
        )

    # %% when a try has failed

    def failures_that_count(self, *, name: str) -> list[FailedValue]:
        """
        What failed in this very step counts in any case, since the next try would most
        likely end the same way. What failed in earlier ones has to weigh enough.

        :param name: What the number is called.
        :return: What was taken for a number and is not to be taken again, the latest
            one last.
        """
        now = [each for each in self.failed_now if each.target.field == name]
        earlier = [
            each
            for each in self.coordinator.experience.failures_of(step=self, name=name)
            if each.counts_for(is_simulation=self.is_in_simulation) and each not in now
        ]
        return [*earlier, *now]

    def learn_from_try(
        self, *, worked: bool, source: Source, causes: Sequence[Cause] = ()
    ) -> list[FailedValue]:
        """
        Keeps what came out of one try while the step goes on. After a failure, the
        numbers that did not work are decided anew.

        :param worked: Whether the try ended as wanted.
        :param source: Who has tried it.
        :param causes: What most likely made it fail.
        :return: What was kept of the failure, or what the try speaks against.
        """
        experience = self.coordinator.experience
        if worked:
            return experience.note_what_worked(step=self, source=source)
        kept = []
        for cause in [*causes, *self._causes_by_experts(source=source, causes=causes)]:
            decision = cause.decision
            if decision.chosen is not None:
                self.did_not_work(option=decision.chosen, why=cause.because)
            name = decision.field if decision.chosen is None else decision.chosen.name
            target = self.target_named(name=name)
            if target is not None and decision.is_made:
                kept.append(
                    experience.keep_failure(
                        step=self, cause=cause, target=target, source=source
                    )
                )
        self.failed_now += [each for each in kept if each not in self.failed_now]
        self._find_other_numbers(names={each.target.field for each in kept})
        return kept

    def _causes_by_experts(
        self, *, source: Source, causes: Sequence[Cause]
    ) -> list[Cause]:
        """
        Has every system say why a try failed. One that breaks says nothing.

        :param causes: What whoever looked on has found. That counts more, so nothing
            is added about the same decisions.
        :return: What else may have made it fail.
        """
        found: dict[str, Cause] = {}
        for expert in self.experts:
            try:
                said = expert.explain_failure(step=self, source=source, causes=causes)
            except Exception:  # noqa: BLE001  whatever it is, it is that system's
                continue
            for each in said:
                found.setdefault(each.decision.field, each)
        seen = {each.decision.field for each in causes}
        return [each for name, each in found.items() if name not in seen]

    def _find_other_numbers(self, *, names: set[str]) -> None:
        """
        Decides those of the numbers anew that have just failed.
        """
        numbers = [
            each
            for each in self.to_decide
            if isinstance(each, OpenNumber) and each.name in names
        ]
        if not numbers:
            return
        for decision in FindingNumbers(step=self, numbers=numbers).decide():
            decision.earlier = self.decisions.get(decision.field)
            self._take(decision=self._keep_to_bounds(decision=decision))

    def try_instead(self, *, field_name: str, option: str, source: Source) -> Decision:
        """
        Takes the option that lost, to find out who was right.

        :raises OnlyInSimulation: If something could really break.
        :raises OptionIsForbidden: If the world or a warning speaks against it. That is
            no question of trust.
        """
        if not source.is_simulation:
            raise OnlyInSimulation(option=option, source=source)
        before = self.decisions[field_name]
        forbidden = [
            str(each)
            for each in before.left_out.get(option, ())
            if isinstance(each, Fact) or each.cannot_be_undone
        ]
        if forbidden:
            raise OptionIsForbidden(option=option, reasons=forbidden)
        options = self.open_field(name=field_name).options
        return self._take(
            decision=Decision(
                step=self,
                field=field_name,
                chosen=next(each for each in options if each.name == option),
                settled_by=By.A_TRY,
                because=f"it lost against {before.value}",
                earlier=before,
                is_first_choice=False,
            )
        )

    # %% afterwards

    def reached(self, **values: Any) -> list[Decision]:
        """
        Holds what stood in the action that ran against what was decided.

        :param values: By field, what the action had.
        :return: The decisions that got lost on the way.
        """
        for name, decision in self.decisions.items():
            if name not in values or not decision.is_made:
                continue
            there = values[name]
            if decision.number is not None and isinstance(there, int | float):
                is_there = math.isclose(there, decision.number, rel_tol=1e-6)
            else:
                is_there = there == decision.value
            decision.reached_the_action = is_there
        return [
            each for each in self.decisions.values() if each.reached_the_action is False
        ]

    def finish(
        self,
        *,
        done: bool,
        source: Source,
        failure: str = "",
        wrong_facts: Sequence[Fact] = (),
        measured: Sequence[Measured] = (),
    ) -> Ending:
        """
        Holds the step against what was written down before it, finds out whose mistake
        it was if something went wrong, and passes on what is to be learned.

        :param done: Whether the action says that it is done. That alone does not count
            as success.
        :param failure: Why it is not done.
        :param wrong_facts: What turned out not to be so in the world.
        :param measured: What was measured of the thing meanwhile.
        :raises StepIsOver: If it was finished before.
        """
        if self.ending is not None:
            raise StepIsOver(step_name=self.name)
        judging = Judging(
            step=self,
            done=done,
            source=source,
            failure=failure,
            wrong_facts=wrong_facts,
        )
        self.ending = judging.judge()
        self.ending.measured = tuple(measured)
        self.coordinator.learn(step=self)
        self.coordinator.pass_on(step=self, source=source)
        return self.ending
