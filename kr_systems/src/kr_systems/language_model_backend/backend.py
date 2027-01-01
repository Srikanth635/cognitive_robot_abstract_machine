"""
The language model backend: a generative backend of KRROOD, as the probabilistic one is.

It offers fully specified actions for an underspecified one, the best first. The
coordinator decides which option it is and how fast to go, and CRAM works out the poses::

    backend = LanguageModelBackend(robot=robot, coordinator=coordinator, model=model)
    context.require_extension(extension_type=StatementGrounding).query_backend = backend
"""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from inspect import isclass

from kr_systems.coordinator import Cause, Coordinator, FailedValue, Source
from kr_systems.coordinator.cram import Helpers
from kr_systems.cram_interface.actions import Action
from kr_systems.cram_interface.plans import PlanExecutor, StatementGrounding
from kr_systems.cram_interface.robots import AbstractRobot
from kr_systems.cram_interface.statecharts import (
    LifeCycleValue,
    StatechartNode,
    StatementNode,
)
from kr_systems.cram_interface.world import World
from kr_systems import Model
from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.entity_query_language.backends import (
    EntityQueryLanguageGenerativeBackend,
    GenerativeBackend,
)
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.unstated_fields import UnstatedFieldTreatment
from krrood.parametrization.model_registries import FullyFactorizedRegistry
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.patterns.classproperty import classproperty
from typing_extensions import Any, Iterable, Iterator, Sequence
from kr_systems.world.world_agent import WorldAgent

from kr_systems.language_model_backend import carrying_out
from kr_systems.language_model_backend.damage import WorldBeforeTheAttempt
from kr_systems.language_model_backend.exceptions import SeveralActionsInOne
from kr_systems.language_model_backend.filling import Filling
from kr_systems.language_model_backend.statements import (
    TakingOver,
    has_listed_part,
    has_open_part,
    patterns_in,
    stated_values,
)
from kr_systems.language_model_backend.thinking import Thought
from kr_systems.language_model_backend.values import (
    BackendMemory,
    Basis,
    ResolvedValue,
    Stop,
    StopReason,
)


@dataclass(kw_only=True, eq=False)
class SharedByCopies:
    """
    What a backend has in common with its copies in the trials.
    """

    coordinator: Coordinator
    """
    Whoever decides.
    """

    home: World
    """
    The world that the plan is really carried out in.
    """

    model: Model | None = None
    """
    The language model that may be asked.

    Without one, only what the systems know themselves and what was kept from earlier
    runs counts.
    """

    most_questions: int = 40
    """
    How many questions it may be asked for one action.
    """

    others: list[GenerativeBackend] = field(default_factory=list)
    """
    Where a statement is passed on to that nobody here can fill.
    """

    memory: BackendMemory = field(default_factory=BackendMemory)
    """
    What was offered, and what each value rests on.
    """

    helpers: Helpers = field(init=False)
    """
    What the careful ways share.
    """

    world_agent: WorldAgent = field(init=False)
    """
    Whoever is asked about the world that the plan is really carried out in.
    """

    thoughts: list[Thought] = field(default_factory=list)
    """
    What was decided for every statement so far, in the order of the statements.
    """

    def __post_init__(self) -> None:
        """
        Lets the careful ways read values from the same systems that the coordinator
        asks.
        """
        self.helpers = Helpers.from_coordinator(coordinator=self.coordinator)
        self.world_agent = WorldAgent(world=self.home)

    def __deepcopy__(self, memo: dict) -> SharedByCopies:
        """
        :return: This very object, so that nothing gets lost in a copy.
        """
        return self


@dataclass(kw_only=True)
class LanguageModelBackend(GenerativeBackend):
    """
    Fills open actions with what knowledge systems and a language model decide.
    """

    robot: AbstractRobot
    """
    The robot that acts.

    In a trial it is the one in the copied world.
    """

    coordinator: dataclasses.InitVar[Coordinator]
    """
    Whoever decides.
    """

    model: dataclasses.InitVar[Model | None] = None
    """
    The language model that may be asked.
    """

    others: dataclasses.InitVar[Iterable[GenerativeBackend]] = ()
    """
    Where a statement is passed on to that nobody here can fill.
    """

    candidates_to_try: int = 50
    """
    How many candidates a plan takes of a statement without a limit of its own.

    It has to be the same number as in the plan, since the options share it.
    """

    candidates_per_turn: int = 10
    """
    How many candidates of one option are offered before the next option has its turn.
    """

    unstated_field_treatment: UnstatedFieldTreatment = (
        UnstatedFieldTreatment.KEEP_DEFAULTS
    )
    """
    What the plan does not state and has a default stays, unless somebody has a reason
    to change it.
    """

    what_is_damage: str = (
        "What is spilled counts as damage that cannot be undone, just as what is broken "
        "does."
    )
    """
    What a language model is told that reads the warnings of the knowledge systems.
    """

    shared: SharedByCopies = field(init=False, repr=False)
    """
    What the copies in the trials have in common with this one.
    """

    def __post_init__(
        self,
        coordinator: Coordinator,
        model: Model | None,
        others: Iterable[GenerativeBackend],
    ) -> None:
        """
        Warnings count for good, since nobody stands beside the plan to weigh them.
        """
        coordinator.weighs_warnings_again = False
        coordinator.counts_as_damage = self.what_is_damage
        self.shared = SharedByCopies(
            coordinator=coordinator,
            home=self.robot._world,
            model=model,
            others=[*others],
        )

    # %% what KRROOD asks

    @classproperty
    def reads_state(cls) -> bool:
        """
        The digital twin is looked at in this process.
        """
        return True

    @property
    def memory(self) -> BackendMemory:
        """
        What was offered, and what each value rests on.
        """
        return self.shared.memory

    @property
    def is_in_trial(self) -> bool:
        """
        Whether this works in a copy of the world.
        """
        return self.robot._world is not self.shared.home

    def can_generate(self, *, unstated_field: FactoryParameter) -> bool:
        """
        Whether that is so shows only with the whole statement, and if not, the step
        stops with the reason.
        """
        return True

    def value_to_generate(self, *, unstated_field: FactoryParameter) -> Any:
        """
        Only an action is taken apart.

        A pose is chosen as a whole.
        """
        kind = unstated_field.dataclass_type
        if kind is not None and issubclass(kind, Action):
            return super().value_to_generate(unstated_field=unstated_field)
        return ...

    def _evaluate(self, *, expression: Match[Action]) -> Iterator[Action]:
        try:
            filling = Filling.from_statement(statement=expression, robot=self.robot)
        except SeveralActionsInOne as problem:
            self._stop(
                statement=expression,
                reason=StopReason.NOBODY_CAN_FILL,
                because=str(problem),
            )
            return
        if filling is None:
            yield from self._pass_on(
                statement=expression, because="no thing in it is known"
            )
            return
        thought = self._thought(filling=filling)
        why = thought.reason_to_stop()
        if why is None:
            yield from self._offer(statement=expression, thought=thought)
            return
        reason, because = why
        thought.finish(done=False, failure=f"not begun: {because}")
        if reason is StopReason.NOBODY_CAN_FILL:
            yield from self._pass_on(statement=expression, because=because)
        else:
            self._stop(statement=expression, reason=reason, because=because)

    # %% with a plan

    def join(self, *, executor: PlanExecutor) -> None:
        """
        Has the statements of a plan answered by this backend, carried out as it was
        decided, and learned from.

        Without it, the backend answers too, but the careful ways are left out, and
        nothing is learned.

        :param executor: Whoever carries the plan out.
        """
        groundings = [
            executor.context.require_extension(extension_type=StatementGrounding),
            *executor.supplied_context_extensions,
        ]
        for each in groundings:
            if isinstance(each, StatementGrounding):
                each.query_backend = self
                self.candidates_to_try = each.candidates_to_try
        carrying_out.join(shared=self.shared, executor=executor)

    def think_ahead(self, *, plan: StatechartNode) -> None:
        """
        Decides everything that is open in a plan before the robot begins.

        Right before each action, only the world is looked at once more. What is done
        with a thing after something impossible is left open until it turns out
        otherwise.

        :param plan: The plan, which does not run yet.
        """
        statements = [
            each.statement
            for each in (plan, *_nodes_below(node=plan))
            if isinstance(each, StatementNode)
        ]
        fillings = []
        for each in statements:
            self.state_fields_to_generate(expression=each)
            try:
                filling = Filling.from_statement(statement=each, robot=self.robot)
            except SeveralActionsInOne:
                continue
            if filling is not None:
                fillings.append(filling)
        impossible = set()
        for number, filling in enumerate(fillings):
            if filling.thing.root in impossible:
                continue
            following = (
                each
                for each in fillings[number + 1 :]
                if each.thing.root is filling.thing.root
            )
            filling.followed_by = next(following, None)
            kind = filling.followed_by and filling.followed_by.core._type_
            thought = self._think(filling=filling, followed_by=kind)
            if thought.is_nothing_possible:
                impossible.add(filling.thing.root)

    # %% deciding

    def _thought(self, *, filling: Filling) -> Thought:
        """
        :return: What was decided for a statement beforehand, held against the world as
            it is, or else what is decided now.
        """
        known = next(
            (
                each
                for each in self.shared.thoughts
                if each.filling.whole is filling.whole
                and each.filling.robot is self.robot
                and not each.is_over
            ),
            None,
        )
        if known is None:
            return self._think(filling=filling)
        with self._standing_still():
            known.look_again()
        return known

    def _think(
        self, *, filling: Filling, followed_by: type[Action] | None = None
    ) -> Thought:
        """
        :param followed_by: What is done with the thing next, if that is known.
        :return: What the coordinator decides for a statement, with the world as it is.
        """
        with self._standing_still():
            agent = self._world_agent()
            agent.carries_nothing(thing=filling.thing)
            one = filling.one_action(
                coordinator=self.shared.coordinator,
                followed_by=followed_by,
                world=agent,
            )
            thought = Thought(
                filling=filling,
                one=one,
                helpers=self.shared.helpers,
                is_at_home=not self.is_in_trial,
            )
            thought.prepare()
        self.shared.thoughts.append(thought)
        return thought

    def _world_agent(self) -> WorldAgent:
        """
        :return: Whoever is asked about the world, for the real one always the same.
        """
        if self.is_in_trial:
            return WorldAgent(world=self.robot._world)
        return self.shared.world_agent

    @contextlib.contextmanager
    def _standing_still(self) -> Iterator[None]:
        """
        As long as it lasts, the language model can be asked.
        """
        coordinator, model = self.shared.coordinator, self.shared.model
        asking = (
            contextlib.nullcontext()
            if model is None
            else coordinator.asking(model, most=self.shared.most_questions)
        )
        with coordinator.moving(is_moving=False), asking:
            yield

    # %% offering

    def _offer(self, *, statement: Match, thought: Thought) -> Iterator[Action]:
        """
        :return: The candidates of a statement, those of the best option first.
        """
        limit = statement._limit_ or self.candidates_to_try
        if has_open_part(value=statement):
            candidates = self._filled(statement=statement, thought=thought, limit=limit)
        else:
            candidates = self._in_order(statement=statement, thought=thought)
        failure, candidate = "", None
        try:
            for decision, candidate in candidates:
                core = action_in(whole=candidate, kind=thought.filling.core._type_)
                thought.write_new_numbers(action=core)
                self._remember(thought=thought, decision=decision, candidate=candidate)
                before = self._before_the_attempt(thought=thought)
                yield candidate
                if not _has_failed(candidate=candidate):
                    continue
                failure = "the robot could not do it"
                damage = self._damage(before=before, thought=thought)
                if damage:
                    failure = damage
                    reason = StopReason.DAMAGE_HAPPENED
                    self._stop(statement=statement, reason=reason, because=damage)
                    return
                self._learn_from_failure(thought=thought)
            if thought.is_stopped:
                failure = "nobody could fill it"
                return
            if candidate is None:
                reason = StopReason.NOTHING_POSSIBLE
                failure = "CRAM found no way to do what was decided"
            else:
                reason, failure = thought.reason_nothing_is_left()
            self._stop(statement=statement, reason=reason, because=failure)
        finally:
            if (
                not failure
                and candidate is not None
                and _has_failed(candidate=candidate)
            ):
                failure = "the robot could not do it"
            self._end(thought=thought, failure=failure)

    def learn_from_try(
        self,
        *,
        thought: Thought,
        worked: bool,
        source: Source,
        causes: Sequence[Cause] = (),
    ) -> list[FailedValue]:
        """
        Has what came out of a try decide what is taken next.

        For whoever tries a candidate out before the robot does it, such as in a physics
        simulation.

        :param thought: What was decided for the statement.
        :param worked: Whether the try ended as wanted.
        :param source: Who has tried it.
        :param causes: What most likely made it fail.
        :return: What was kept of it.
        """
        with self._standing_still():
            return thought.learn_from_try(worked=worked, source=source, causes=causes)

    def _learn_from_failure(self, *, thought: Thought) -> None:
        """
        Learns from an attempt that failed, as far as somebody has looked on.
        """
        watch = thought.watch
        if watch is None or self.is_in_trial:
            thought.follow_anew()
            return
        self.learn_from_try(
            thought=thought, worked=False, source=watch.source, causes=watch.causes()
        )

    def _end(self, *, thought: Thought, failure: str) -> None:
        """
        Closes what was thought of a statement once nobody asks for more of it.

        :param failure: What went wrong; empty if nothing did, or nothing was done.
        """
        if self.is_in_trial:
            self.shared.thoughts.remove(thought)
        elif failure:
            thought.finish(done=False, failure=failure)

    def _filled(
        self, *, statement: Match, thought: Thought, limit: int
    ) -> Iterator[tuple[Any, Action]]:
        """
        Fills what is open with what was decided, and leaves the rest as the plan says.

        The options take turns, the best one first, so that one that the robot cannot
        reach does not hold up the others.

        :return: The candidates, each with the decision behind it.
        """
        options = thought.ranked or [None]
        turn = max(1, min(self.candidates_per_turn, limit // len(options)))
        waiting = deque(
            (
                decision,
                self._candidates_of(
                    statement=statement, thought=thought, decision=decision, share=limit
                ),
            )
            for decision in options
        )
        left = limit
        while waiting and left > 0 and not thought.is_stopped:
            decision, candidates = waiting.popleft()
            tried = 0
            for candidate in itertools.islice(candidates, min(turn, left)):
                tried += 1
                yield decision, candidate
            left -= tried
            if tried == turn:
                waiting.append((decision, candidates))

    def _candidates_of(
        self, *, statement: Match, thought: Thought, decision: Any, share: int
    ) -> Iterator[Action]:
        """
        :param share: How many of them are asked for at most.
        :return: The candidates for one option; none if something stays open.
        """
        pattern = self._pattern(
            statement=statement, thought=thought, decision=decision, share=share
        )
        if pattern is None:
            return
        instances = EntityQueryLanguageGenerativeBackend().evaluate(expression=pattern)
        satisfying = statement._select_satisfying_(instances=instances)
        yield from satisfying._evaluate_natively_()

    def _pattern(
        self, *, statement: Match, thought: Thought, decision: Any, share: int
    ) -> Match | None:
        """
        :return: The statement with everything filled; none if something is still open
            that nobody can fill.
        """
        filling = thought.filling
        filled = filling.filled(one=thought.one, decision=decision, share=share)
        taking_over = TakingOver(replaced=filling.replaced)
        pattern = taking_over.merged(filled=filled, stated=statement)
        if not taking_over.left_open:
            return pattern
        thought.is_stopped = True
        names = ", ".join(
            f"{each._type_.__name__}.{name}" for each, name in taking_over.left_open
        )
        self._stop(
            statement=statement,
            reason=StopReason.NOBODY_CAN_FILL,
            because=f"nobody can say what {names} is to be",
        )
        return None

    def _in_order(
        self, *, statement: Match, thought: Thought
    ) -> Iterator[tuple[Any, Action]]:
        """
        Everything is stated or listed, so nothing is added: only the order changes, and
        the numbers that the plan does not give.

        :return: The candidates of the plan, each with the decision behind it.
        """
        one, filling = thought.one, thought.filling
        found = EntityQueryLanguageGenerativeBackend().evaluate(expression=statement)
        if one.open is None:
            for candidate in found:
                self._set_numbers(candidate=candidate, thought=thought)
                yield None, candidate
            return
        for decision in thought.ranked:
            self._open_up(one=one, decision=decision)
        by_decision: dict[int, list[Action]] = {id(each): [] for each in thought.ranked}
        for candidate in found:
            core = action_in(whole=candidate, kind=filling.core._type_)
            behind = filling.options_by_value(one=one, action=core)
            if behind is not None and id(behind) in by_decision:
                by_decision[id(behind)].append(candidate)
        for decision in thought.ranked:
            for candidate in by_decision[id(decision)]:
                self._set_numbers(candidate=candidate, thought=thought)
                yield decision, candidate

    @staticmethod
    def _open_up(*, one: Any, decision: Any) -> None:
        """
        Has the values of an option noted, so that they lead back to it.
        """
        if one.places is not None:
            for _ in one.places.offer(decision=decision):
                pass
        elif one.ways_of_holding is not None:
            one.ways_of_holding.offer(decision=decision)
        else:
            one.candidates.offer(decision=decision)

    @staticmethod
    def _set_numbers(*, candidate: Action, thought: Thought) -> None:
        """
        Writes the numbers that were decided into an action that says nothing of them.
        """
        core = action_in(whole=candidate, kind=thought.filling.core._type_)
        for name, number in thought.one.numbers_decided.items():
            if name in vars(core) and vars(core)[name] is None:
                setattr(core, name, number)

    # %% passing on and stopping

    def _pass_on(self, *, statement: Match, because: str) -> Iterator[Action]:
        """
        Lets another backend answer, if one is there that really knows candidates.

        :param because: Why nobody here can.
        """
        other = self._who_knows(statement=statement)
        if other is None:
            reason = StopReason.NOBODY_CAN_FILL
            self._stop(statement=statement, reason=reason, because=because)
            return
        name = type(other).__name__
        for candidate in other.evaluate(expression=statement):
            values = [
                ResolvedValue(
                    action=type(candidate),
                    offered_in=candidate,
                    field_name=each.name,
                    value=getattr(candidate, each.name),
                    basis=Basis.PASSED_ON,
                    because=because,
                    chosen_by=name,
                    is_risk_known=False,
                )
                for each in dataclasses.fields(candidate)
                if each.name in stated_values(pattern=statement)
            ]
            if not self.is_in_trial:
                self.memory.values += values
            yield candidate

    def _who_knows(self, *, statement: Match) -> GenerativeBackend | None:
        """
        A model that was never trained gives anything at all, so it is not asked.

        :return: The backend that a statement can be passed on to.
        """
        open_fields = [
            pattern._factory_parameters_[name]
            for pattern in patterns_in(pattern=statement)
            for name, value in stated_values(pattern=pattern).items()
            if value is ...
        ]
        kinds = [each.type_endpoint for each in open_fields]
        if all(isclass(each) and issubclass(each, Enum) for each in kinds):
            is_a_choice = kinds or has_listed_part(value=statement)
            return EntityQueryLanguageGenerativeBackend() if is_a_choice else None
        return next(
            (
                each
                for each in self.shared.others
                if not (
                    isinstance(each, ProbabilisticBackend)
                    and isinstance(each.model_registry, FullyFactorizedRegistry)
                )
            ),
            None,
        )

    def _stop(self, *, statement: Match, reason: StopReason, because: str) -> None:
        """
        Notes why nothing is offered, or nothing more.
        """
        self.memory.stops.append(
            Stop(
                action=statement._type_,
                reason=reason,
                because=because,
                is_in_trial=self.is_in_trial,
            )
        )

    # %% after an attempt

    def _before_the_attempt(self, *, thought: Thought) -> WorldBeforeTheAttempt | None:
        """
        Has the world agent keep how the world is at the beginning of the step.

        :return: How the world is now; none in a trial, where nothing can be damaged.
        """
        if self.is_in_trial:
            return None
        self.shared.world_agent.begin_step(step=thought.one.step)
        pours = thought.filling.lets_something_out
        return WorldBeforeTheAttempt.from_robot(robot=self.robot, pours=pours)

    @staticmethod
    def _damage(*, before: WorldBeforeTheAttempt | None, thought: Thought) -> str:
        """
        :return: What was damaged by an attempt that failed, in words; empty if nothing.
        """
        if before is None:
            return ""
        damaged = before.damaged()
        if damaged:
            return "; ".join(map(str, damaged))
        thing = thought.one.thing
        if before.pours and thought.is_warned_of and not before.measures(thing=thing):
            name = thing.root.name.name
            return f"nobody can see whether something of {name} was spilled"
        return ""

    # %% what each value rests on

    def _remember(self, *, thought: Thought, decision: Any, candidate: Action) -> None:
        """
        Notes where every value of a candidate comes from.

        Not in a trial, whose copy of the world would be kept for good.
        """
        if self.is_in_trial:
            return
        pattern = thought.filling.core
        core = action_in(whole=candidate, kind=pattern._type_)
        stated = stated_values(pattern=pattern)
        decisions = thought.one.step.decisions
        values = []
        for each in dataclasses.fields(core):
            if not each.init or each.name.startswith("_"):
                continue
            value = getattr(core, each.name)
            settled = decisions.get(each.name)
            if each.name == thought.one.open:
                settled = decision
            if settled is None and value is None:
                continue
            values.append(
                self._resolved(
                    core=core,
                    name=each.name,
                    value=value,
                    decision=settled,
                    is_given=stated.get(each.name, ...) is not ...
                    and each.name != thought.one.open,
                )
            )
        for each in (*thought.one.step.ways, *thought.one.step.numbers):
            if each.name not in vars(core) and each.name in decisions:
                settled = decisions[each.name]
                values.append(
                    self._resolved(
                        core=core,
                        name=each.name,
                        value=settled.value,
                        decision=settled,
                        is_given=False,
                    )
                )
        values += [
            ResolvedValue(
                action=type(core),
                offered_in=core,
                field_name=name,
                value=None,
                basis=Basis.DEFAULT,
                because=because,
                is_risk_known=False,
            )
            for name, because in thought.one.step.unsure_of.items()
        ]
        self.memory.values += values

    @staticmethod
    def _resolved(
        *, core: Action, name: str, value: Any, decision: Any, is_given: bool
    ) -> ResolvedValue:
        """
        :param is_given: Whether the plan says it.
        """
        if is_given:
            basis = Basis.GIVEN
        elif decision is None:
            basis = Basis.MEASURED
        elif not decision.is_made:
            basis = Basis.DEFAULT
        else:
            basis = Basis.from_decision(decision=decision)
        is_ours = decision is not None and not is_given
        return ResolvedValue(
            action=type(core),
            offered_in=core,
            field_name=name,
            value=value,
            basis=basis,
            because=decision.because if is_ours else "",
            decision=decision if is_ours else None,
            chosen_by="CRAM" if basis is Basis.PASSED_ON else "",
            is_risk_known=not is_ours or decision.is_risk_known,
        )


# %% looking at candidates


def action_in(*, whole: Action, kind: type[Action]) -> Action:
    """
    :return: The action of a class in one that can wrap it in others.
    """
    if isinstance(whole, kind):
        return whole
    parts = (getattr(whole, each.name, None) for each in dataclasses.fields(whole))
    found = (
        action_in(whole=each, kind=kind) for each in parts if isinstance(each, Action)
    )
    return next((each for each in found if each is not None), None)


def _nodes_below(*, node: StatechartNode) -> Iterator[StatechartNode]:
    """
    A plan that is not compiled yet only has its children in a list.

    :return: Everything below a node of a plan, in the order of the plan.
    """
    for each in getattr(node, "nodes", ()):
        yield each
        yield from _nodes_below(node=each)


def _has_failed(*, candidate: Action) -> bool:
    """
    :return: Whether a candidate was carried out, and failed.
    """
    return (
        candidate.belongs_to_statechart()
        and candidate.life_cycle_state is LifeCycleValue.FAILED
    )
