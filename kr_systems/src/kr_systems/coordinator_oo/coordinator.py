"""
Where everything comes together.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from kr_systems.knowledge_core import (
    Asking,
    BasicFacts,
    Claim,
    Contract,
    Evidence,
    InUse,
    KnowledgeSystem,
    Learned,
    Statement,
    Surprise,
    TellsBasicFacts,
)
from typing_extensions import Any, Iterator, Mapping, Sequence

from kr_systems.coordinator_oo.exceptions import (
    CoordinatorError,
    EndingsNotAboutClash,
    NothingLeftOpen,
    OptionNamesNotUnique,
    RobotIsMoving,
    SourcesDiffer,
    SystemNamesNotUnique,
)
from kr_systems.coordinator_oo.experience import Experience, KnownEnding
from kr_systems.coordinator_oo.experts import Expert
from kr_systems.coordinator_oo.guarding import Guard
from kr_systems.coordinator_oo.listening import Listener
from kr_systems.coordinator_oo.judging import Ending
from kr_systems.coordinator_oo.measured_things import MeasuredThings
from kr_systems.coordinator_oo.parts import (
    CheckedValue,
    Decision,
    Measure,
    Open,
    Question,
    Reading,
    Said,
    ShownReading,
    Source,
    Value,
    WorldQuestion,
)
from kr_systems.coordinator_oo.remembering import KeptAnswers, Remembering
from kr_systems.coordinator_oo.step import Step
from kr_systems.coordinator_oo.structure import Failure, Situation, in_order
from kr_systems.coordinator_oo.tracing import Tracing, relied_on
from kr_systems.coordinator_oo.trusting import (
    Clash,
    KeptByCoordinator,
    Trust,
    TrustChange,
    how_sure,
)
from kr_systems.coordinator_oo.words import Ended, IfSystemBreaks, Mistake, Says

# %% what comes back


@dataclass(kw_only=True)
class Pending:
    """
    An answer that may still have to come.
    """

    asked: Future | None = None
    """
    The model being asked.

    None if nobody can be asked.
    """

    @property
    def is_asked(self) -> bool:
        """
        Whether a model is being asked.
        """
        return self.asked is not None

    def result(self) -> Any:
        """
        Waits for the answer.

        :return: The answer as data; none if there is none.
        """
        return self.asked.result() if self.asked is not None else None


@dataclass(eq=False, kw_only=True)
class Lesson(Statement):
    """
    What a system has kept from a step, in its own store.
    """

    system: str
    """
    The name of the system.
    """

    words: str
    """
    What it has learned.
    """

    source: str
    """
    Who has looked.
    """

    step_name: str
    """
    The sort of step.
    """

    is_learned: bool = True
    """
    Whether it learned anything.

    Otherwise it broke, and the words say why.
    """

    def __str__(self) -> str:
        """
        :return: The lesson in words.
        """
        return f"{self.system} learned {self.words}"


@dataclass(kw_only=True)
class LentModel:
    """
    One time that the model was lent to a system.
    """

    system: str
    """
    The name of the system.
    """

    asking: Asking
    """
    What the system asked it.
    """


@dataclass(kw_only=True)
class QuestionOfSystem:
    """
    A question that a system put to the model that was lent to it.
    """

    system: str
    """
    The name of the system.
    """

    subject: str
    """
    What the question was about.
    """


# %% the coordinator


@dataclass(eq=False, kw_only=True)
class Coordinator(KnowledgeSystem):
    """
    Brings several knowledge systems together for one step of a plan::

        coordinator = Coordinator(experts=[...], memory="coordinator.json")
        with coordinator.asking(model):
            step = coordinator.step(name="PlaceAction", words="put the jar away", ...)
            step.prepare()

    It has no knowledge of households. It knows what each system is for, in the words of
    that system, and has fixed rules for whose word counts when.
    """

    experts: Sequence[Expert]
    """
    The systems that can be asked.
    """

    guards: Sequence[Guard] = ()
    """
    The systems that work out bounds, which hold whatever was decided before.
    """

    listeners: Sequence[Listener] = ()
    """
    The systems that look on while a plan is tried out.

    They have no say.
    """

    memory: Path | str | None = None
    """
    A file for what it learns.

    Without one, that is forgotten with this object.
    """

    if_a_system_breaks: IfSystemBreaks = IfSystemBreaks.GO_ON_CAREFULLY
    """
    What is done if a system breaks that could have warned.
    """

    sure_enough: float = 0.95
    """
    How sure it has to be before it trusts one system more than another.
    """

    times_for_a_number: int = 3
    """
    How often a model is asked for a number, all at once.

    The one in the middle counts.
    """

    weighs_warnings_again: bool = True
    """
    Whether an option that a warning took away is weighed again if a system says of each
    other option itself that it does not suit.

    Whoever carries out a plan without a person beside it leaves it out for good.
    """

    counts_as_damage: str = ""
    """
    What counts as damage that cannot be undone besides what is broken or hurt, in a
    sentence for a model.

    A warning that was read before without that is read once more.
    """

    steps: list[Step] = field(default_factory=list, init=False)
    """
    The steps that were made with this object.
    """

    decisions: list[Decision] = field(default_factory=list, init=False)
    """
    Everything that was decided in them, also what was replaced later.
    """

    lessons: list[Lesson] = field(default_factory=list, init=False)
    """
    What the systems have learned from the steps of this object.
    """

    lent: list[LentModel] = field(default_factory=list, init=False)
    """
    What the systems asked the model that was lent to them.
    """

    asked_by_systems: list[QuestionOfSystem] = field(default_factory=list, init=False)
    """
    The same in short, and of every system: each question that really was put.
    """

    basic_facts: BasicFacts = field(init=False)
    """
    What the systems know of sizes and weights, side by side, so that nobody asks for
    what another one knows.
    """

    endings: list[Ending] = field(init=False)
    """
    How every step ended so far, also those from before.
    """

    experience: Experience = field(init=False)
    """
    What was worked out in earlier steps, as objects, and what runs say to it.
    """

    trust: Trust = field(init=False)
    """
    Whom to trust for what.
    """

    _measured: MeasuredThings = field(init=False, repr=False)
    """
    What was measured on things, as one more system that knows sizes.
    """

    _kept: Learned = field(init=False, repr=False)
    """
    The file for what it learns.
    """

    _told_to_systems: Learned = field(init=False, repr=False)
    """
    What a model has answered to the systems that it was lent to.
    """

    _clashes_by_step: defaultdict[int, list[Clash]] = field(
        default_factory=lambda: defaultdict(list), init=False, repr=False
    )
    """
    What two systems wanted differently in each step.
    """

    _is_moving: bool = field(default=False, init=False, repr=False)
    """
    Whether the robot moves, so that nobody can be asked.
    """

    _waiting: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="question"
        ),
        init=False,
        repr=False,
    )
    """
    Where models are waited for.

    Nothing of the world, of a system or of what is kept is touched from there.
    """

    in_use = InUse(lambda: Coordinator(experts=()))

    def __post_init__(self) -> None:
        """
        Opens the files for what is kept, and lets everybody be asked through them.
        """
        names = [each.name for each in (*self.experts, *self.guards)]
        if len({*names}) < len(names):
            raise SystemNamesNotUnique(names=names)
        self._kept = Learned(
            self.memory, sorts=tuple(KeptByCoordinator), error=CoordinatorError
        )
        self._told_to_systems = Learned(
            self._file_beside(content="told to systems"),
            sorts=tuple(KeptAnswers),
            error=CoordinatorError,
        )
        self.experience = Experience(path=self._file_beside(content="experience"))
        self._measured = MeasuredThings(experience=self.experience)
        self.basic_facts = BasicFacts(systems=self._systems_with_basic_facts())
        self.basic_facts.connect()
        self.trust = Trust(memory=self._kept, sure_enough=self.sure_enough)
        self.endings = [_ending_before(known=each) for each in self.experience.endings]

    def _systems_with_basic_facts(self) -> list[TellsBasicFacts]:
        """
        :return: The systems behind the experts and guards that know such things as
            sizes and weights, each once.
        """
        found = {
            id(system): system
            for each in (*self.experts, *self.guards)
            for system in vars(each).values()
            if isinstance(system, TellsBasicFacts)
        }
        return [*found.values(), self._measured]

    def _file_beside(self, *, content: str) -> Path | None:
        """
        :param content: What is kept in it, which is part of its name.
        :return: Another file, beside the one for what the coordinator learns.
        """
        if self.memory is None:
            return None
        memory = Path(self.memory)
        return memory.with_name(f"{memory.stem} {content}.json")

    def step(
        self,
        *,
        name: str,
        words: str,
        things: Mapping[str, Any],
        fields: Sequence[Open],
        measures: Sequence[Measure] = (),
        world_questions: Sequence[WorldQuestion] = (),
        given: Any = None,
        given_values: Sequence[Value] = (),
        measured_before: Sequence[Claim] = (),
        names: Mapping[str, str] | None = None,
        sort: Situation | None = None,
        is_in_simulation: bool = False,
    ) -> Step:
        """
        Makes a step.

        The parameters are the fields of :class:`~kr_systems.coordinator_oo.step.Step`.

        :param measured_before: How large and heavy the things are that take part. It is
            held against what is known of their types, before anything moves.

        :raises NothingLeftOpen: If there is nothing to decide.
        :raises OptionNamesNotUnique: If two options or numbers have the same name.
        """
        if not fields:
            raise NothingLeftOpen(step_name=name)
        # one that has read its file again may be another object now
        self.basic_facts.systems = self._systems_with_basic_facts()
        step = Step(
            coordinator=self,
            name=name,
            words=words,
            things=things,
            fields=fields,
            measures=measures,
            world_questions=world_questions,
            given=given,
            given_values=given_values,
            surprises=self._notice(measured=measured_before),
            names=names or {},
            sort=sort,
            is_in_simulation=is_in_simulation,
        )
        readable = [
            each for one in fields for each in step.readable_names(field_name=one.name)
        ]
        if len({*readable}) < len(readable):
            raise OptionNamesNotUnique(step_name=name, names=readable)
        self.steps.append(step)
        return step

    def _notice(self, *, measured: Sequence[Claim]) -> list[Surprise]:
        """
        Holds what was measured on things against what is known of their types, and keeps
        it for the next ones.

        :return: What is not as expected.
        """
        surprises = self.basic_facts.surprises(measured)
        self.experience.keep_measured(
            claims=measured, surprises=surprises, source="the world"
        )
        return surprises

    def expert_named(self, *, name: str) -> Expert:
        """
        :return: The system with a name.
        """
        return next(each for each in self.experts if each.name == name)

    # %% asking a model

    @property
    def model_name(self) -> str | None:
        """
        The name of the model that can be asked now, if any.
        """
        return self._asking.model.name if self._asking is not None else None

    def put(self, *, contract: Contract[Any, Any], about: Any) -> Any:
        """
        Puts one of the five questions and waits for the answer.

        Whoever asks looks first whether it is known already, see :attr:`experience`.

        :param about: What the contract needs for it.
        :return: The answer as data; none if there is none.
        :raises RobotIsMoving: If the robot moves.
        """
        return self.start(contract=contract, about=about).result()

    def start(self, *, contract: Contract[Any, Any], about: Any) -> Pending:
        """
        The same as :meth:`put` without waiting, so that several questions can be put at
        once.

        :raises RobotIsMoving: If the robot moves.
        """
        if self._is_moving:
            raise RobotIsMoving(subject=contract.subject(about))
        if self._asking is None:
            return Pending()
        return Pending(asked=self._waiting.submit(self._asking.put, contract, about))

    @contextlib.contextmanager
    def lending_the_model_to(self, *, expert: Expert | Guard) -> Iterator[None]:
        """
        What a system does not know yet, it finds out from the same model, by its own
        questions.

        If it has put one of them before, it gets the same answer.
        """
        if self._asking is None or self._is_moving or expert.system is None:
            yield
            return
        model = Remembering(
            model=self._asking.model, kept=self._told_to_systems, system=expert.name
        )
        with expert.system.asking(model, most=self._asking.most) as asked:
            try:
                yield
                model.keep_what_was_no_use()
            finally:
                self.asked_by_systems += [
                    QuestionOfSystem(system=expert.name, subject=each)
                    for each in model.asked
                ]
                # not every system keeps a list of them
                if isinstance(asked, Asking) and asked.calls:
                    self.lent.append(LentModel(system=expert.name, asking=asked))

    @contextlib.contextmanager
    def moving(self, *, is_moving: bool = True) -> Iterator[None]:
        """
        As long as it lasts, no model is asked anything.

        A plan that is carried out counts as moving.

        :param is_moving: False for whoever knows that the robot stands still in
            between.
        """
        before, self._is_moving = self._is_moving, is_moving
        try:
            yield
        finally:
            self._is_moving = before

    @property
    def is_moving(self) -> bool:
        """
        Whether the robot moves, so that nobody can be asked.
        """
        return self._is_moving

    # %% learning

    def went_wrong(self, *, step_name: str) -> list[str]:
        """
        :return: What steps of this sort ended in although everything that was said held.
            The model is told that the next time.
        """
        described = (
            f"{', '.join(map(str, each.failure.decided))} led to: {each.because}"
            for each in self.known_failures(step_name=step_name)
        )
        return [*dict.fromkeys(described)]

    def known_failures(self, *, step_name: str) -> list[Ending]:
        """
        :return: How steps of this sort ended for which the coordinator is to blame.
        """
        return [
            each
            for each in self.endings
            if each.step_name == step_name and each.mistake is Mistake.THE_COORDINATOR
        ]

    def note_clash(self, *, step: Step, **about: str | None) -> None:
        """
        Keeps that two systems wanted something different, once for each step.

        :param about: The fields of :class:`~kr_systems.coordinator_oo.trusting.Clash`.
        """
        noted = self._clashes_by_step[id(step)]
        if not any(about.items() <= vars(each).items() for each in noted):
            noted.append(self.trust.note(**about))

    def clashes_during_step(self, *, step: Step) -> list[Clash]:
        """
        :return: What two systems wanted differently in a step.
        """
        return [*self._clashes_by_step[id(step)]]

    def learn(self, *, step: Step) -> None:
        """
        Keeps what is to be learned from a step that is over.

        :meth:`~kr_systems.coordinator_oo.step.Step.finish` calls it.
        """
        ending = step.ending
        self.endings.append(ending)
        earlier = self.experience.endings
        known = self._keep_ending(step=step)
        self._trace(step=step, known=known, earlier=earlier)
        for checked in ending.checked:
            self._learn_from_value(step=step, checked=checked)
        self.experience.add_evidence(step=step, source=ending.source)
        if ending.ended.is_well:
            self._note_own_doing(step=step)
        if (
            ending.mistake is not None
            and ending.mistake.says_nothing_about_who_was_right
        ):
            return
        for shown in step.shown_readings:
            if shown.reading.says is Says.AGAINST:
                self._settle_clashes(step=step, shown=shown)

    def _trace(
        self, *, step: Step, known: KnownEnding, earlier: Sequence[KnownEnding]
    ) -> None:
        """
        Follows what nobody could explain back to what the step rested on. What is
        doubted is asked anew, and what nobody has thought of is kept for a question.
        """
        experience = self.experience
        if known.ended is not Ended.NOT_DONE:
            experience.close_gaps(step=step, came_out=known.came_out)
        tracing = Tracing(now=known, earlier=earlier, surprises=step.surprises)
        trace = step.ending.trace = tracing.trace()
        if trace is None:
            return
        if trace.doubted is not None:
            evidence = Evidence(
                agrees=False,
                what="every failure that nobody could explain rested on it, and no success",
                source=known.source,
                is_simulation=step.is_in_simulation,
            )
            for reading in relied_on(step=step)[trace.doubted]:
                reading.evidence.append(evidence)
        experience.keep_gaps(
            step=step,
            results=trace.open_results,
            because=step.ending.because,
            source=known.source,
        )

    def _keep_ending(self, *, step: Step) -> KnownEnding:
        """
        Keeps how a step ended.
        """
        ending = step.ending
        return self.experience.keep_ending(
            situation=step.sort_of_step,
            ended=ending.ended,
            source=ending.source,
            because=ending.because,
            mistake=ending.mistake,
            whose=ending.whose,
            decided=ending.failure.decided,
            missed=ending.failure.missed,
            rested_on=in_order(relied_on(step=step)),
            came_out=in_order(
                step.measured_result(measure_name=each.measure.name)
                for each in step.expected
                if each.is_met is True
            ),
            was_otherwise=tuple(
                each.what_exactly for each in ending.was_wrong if each.what_exactly
            ),
        )

    def _note_own_doing(self, *, step: Step) -> None:
        """
        Keeps where the robot has put what it moved.
        """
        if "moves" not in step.things:
            return
        for decision in step.decisions.values():
            if decision.chosen is not None:
                self._kept.note(
                    KeptByCoordinator.OWN_DOING,
                    str(step.things["moves"]),
                    {"place": decision.chosen.name},
                    step.ending.source,
                )

    def _settle_clashes(self, *, step: Step, shown: ShownReading) -> None:
        """
        Keeps who was right wherever a system was against what was done.
        """
        reading = shown.reading
        decided = (each.chosen for each in step.decisions.values())
        chosen = {each.name for each in decided if each is not None}
        for clash in self.clashes_during_step(step=step):
            is_about_this = (
                clash.other == reading.expert.name
                and clash.chosen in chosen
                and clash.would_show == reading.would_show
            )
            if clash.right is not None or not is_about_this:
                continue
            outcome = "so" if shown.is_met else "not so"
            self.trust.settle(
                clash=clash,
                right=clash.followed if shown.is_met else clash.other,
                what=f"{clash.would_show}: {outcome}, with {clash.chosen}",
                source=step.ending.source,
            )

    def pass_on(self, *, step: Step, source: Source) -> None:
        """
        Has every system keep what the step showed about its own field.

        That one of them breaks keeps no other from it.
        """
        for expert in self.experts:
            is_learned = True
            try:
                learned = expert.learn(step=step, ending=step.ending, source=source)
            except Exception as error:  # noqa: BLE001  whatever it is, it is that system's
                is_learned = False
                learned = [f"nothing, because of {type(error).__name__}: {error}"]
            self.lessons += [
                Lesson(
                    system=expert.name,
                    words=each,
                    source=source.name,
                    step_name=step.name,
                    is_learned=is_learned,
                )
                for each in learned
            ]

    def _learn_from_value(self, *, step: Step, checked: CheckedValue) -> None:
        """
        Keeps how good each source of a value was, and who of two that said something
        different was right.
        """
        value, measured, source = checked.value, checked.measured, step.ending.source
        for origin in value.origins:
            self.experience.keep_check(
                checked=checked, origin=origin, source=source, seen_in=step.situation
            )
        for clash in self.clashes_during_step(step=step):
            is_about_this = clash.sort == value.sort_of_question and value.source in (
                clash.followed,
                clash.other,
            )
            if clash.right is not None or not is_about_this:
                continue
            other = clash.other if value.source == clash.followed else clash.followed
            verdicts = [
                each.agrees
                for each in step.ending.checked
                if (each.value.source, each.value.property_name)
                == (other, value.property_name)
            ]
            if not verdicts or verdicts[0] is checked.agrees:
                continue
            self.trust.settle(
                clash=clash,
                right=value.source if checked.agrees else other,
                what=f"{measured.property_name} was {measured.value}, {measured.how}",
                source=source,
            )

    def is_reliable(self, *, value: Value) -> bool:
        """
        :return: Whether nothing that a value comes from has been wrong so often about
            such things that one can be sure not to go by it. It is as sure as for a
            change of trust.
        """
        for origin in value.origins:
            subject = origin.source_in_general, value.property_name, value.kind
            verdicts = [
                each.agrees
                for each in self.experience.checks
                if (each.source, each.property, each.kind) == subject
            ]
            wrong, right = verdicts.count(False), verdicts.count(True)
            if how_sure(wrong, right) >= self.trust.sure_enough:
                return False
        return True

    def compare(self, *, clash: Clash, followed: Ending, instead: Ending) -> bool:
        """
        Learns from having tried both what was followed and what lost.

        It tells who was right if only one of them ended well, or if one did everything
        that the other did and more. What went wrong with both has nothing to do with
        the choice.

        :return: Whether it tells who was right.
        :raises SourcesDiffer: If the two were not seen by the same source.
        :raises EndingsNotAboutClash: If they are about something else.
        """
        if followed.source != instead.source:
            raise SourcesDiffer(source=followed.source, other_source=instead.source)
        tried = instead.decided.values()
        is_other_tried = clash.instead is None or clash.instead in tried
        is_followed = clash.chosen in followed.decided.values()
        if not is_followed or clash.chosen in tried or not is_other_tried:
            raise EndingsNotAboutClash(clash=clash)
        is_better = followed.missed < instead.missed
        is_worse = instead.missed < followed.missed
        says_nothing = any(
            each.ended is Ended.CANNOT_TELL
            or (
                each.mistake is not None
                and each.mistake.says_nothing_about_who_was_right
            )
            for each in (followed, instead)
        )
        if is_better == is_worse or says_nothing:
            return False
        self.trust.settle(
            clash=clash,
            right=clash.followed if is_better else clash.other,
            what=f"{clash.chosen} ended {followed.ended}, and "
            f"{clash.instead or 'another'} ended {instead.ended}",
            source=followed.source,
        )
        return True

    def is_own_doing(self, *, thing: Any, place: str) -> bool:
        """
        :return: Whether the robot itself has put something where it is now. That it is
            there then shows nothing about where it belongs, so no system is to learn
            from it.
        """
        return self.own_doing.get(str(thing)) == place

    @property
    def own_doing(self) -> dict[str, str]:
        """
        What the robot itself has put somewhere, and where.
        """
        return {
            thing: entry["answer"]["place"]
            for thing, entry in self._kept[KeptByCoordinator.OWN_DOING].items()
        }

    def forget_own_doing(self, *, thing: Any) -> None:
        """
        Notes that somebody else has moved a thing since.
        """
        self._kept.forget(KeptByCoordinator.OWN_DOING, str(thing))

    # %% what can be asked for

    @property
    def questions(self) -> list[Question]:
        """
        What the systems were asked.
        """
        return [each for step in self.steps for each in step.questions]

    @property
    def readings(self) -> list[Reading]:
        """
        What the statements of the systems mean.
        """
        return [each for step in self.steps for each in step.readings]

    @property
    def said(self) -> list[Said]:
        """
        What the systems said.
        """
        return [each for step in self.steps for each in step.said]

    @property
    def without_help(self) -> list[Said]:
        """
        What the systems warned of, and nothing could be done about.
        """
        return [each for step in self.steps for each in step.without_help]

    @property
    def values(self) -> list[Value]:
        """
        What the properties of things were taken to be, with where that is from.
        """
        return [each for step in self.steps for each in step.values]

    @property
    def clashes(self) -> list[Clash]:
        """
        Every time that two systems wanted something different.
        """
        return self.trust.clashes

    @property
    def trust_changes(self) -> list[TrustChange]:
        """
        Who is trusted more than whom, also what somebody has undone.
        """
        return self.trust.changes

    @property
    def stored(self) -> list[Any]:
        """
        Everything together, as the domain of a variable.
        """
        of_steps = [
            each
            for step in self.steps
            for some in (
                step.facts,
                step.readings,
                step.bounds,
                step.expected,
                step.broken,
            )
            for each in some
        ]
        return [
            *self.questions,
            *self.said,
            *of_steps,
            *self.decisions,
            *self.endings,
            *self.clashes,
            *self.trust_changes,
            *self.values,
            *self.lessons,
            *(note for each in self.listeners for note in each.notes),
            *self.experience.everything,
        ]


def _ending_before(*, known: KnownEnding) -> Ending:
    """
    :return: The ending of a step from an earlier time.
    """
    return Ending(
        step_name=known.situation.action,
        ended=known.ended,
        source=known.source,
        because=known.because,
        mistake=known.mistake,
        whose=known.whose,
        failure=Failure(decided=known.decided, missed=known.missed),
        noticed_before=known.was_otherwise,
    )
