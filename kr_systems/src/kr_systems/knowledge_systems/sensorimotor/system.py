"""Where everything is asked for."""

from __future__ import annotations

import typing
from collections.abc import Mapping
from pathlib import Path

from kr_systems import FindsOutActions, Learned, NoAnswer, Statement

from kr_systems.knowledge_systems.sensorimotor import actions as known
from kr_systems.knowledge_systems.sensorimotor.building import build, join
from kr_systems.knowledge_systems.sensorimotor.checks import FOUND, problems_of, read
from kr_systems.knowledge_systems.sensorimotor.events import OBSERVED
from kr_systems.knowledge_systems.sensorimotor.memory import Remembered, SensorimotorMemory, pace_of
from kr_systems.knowledge_systems.sensorimotor.phases import Action
from kr_systems.knowledge_systems.sensorimotor.questions import AskedAction, PhasesOfAnAction
from kr_systems.knowledge_systems.sensorimotor.runs import Run, hold_against
from kr_systems.knowledge_systems.sensorimotor.words import ImpossibleValue, Role, SensorimotorError, property_called


class SensorimotorSystem(FindsOutActions):
    """
    Says which motion phases an action has, what each needs, and which event ends it::

        system = SensorimotorSystem()
        picking_up = system.expect("PickingUp", object=mug, support=table, hand=gripper)
        phase = variable(Phase, picking_up.phases)
        entity(phase).where(not_(IsReadyToStart(phase=phase)))

    All of it is a hypothesis: a model said what is to be expected, and it is compared with what happened.  Whoever acts decides what to do about it.
    """

    def __init__(self, learned: Path | str | None = None, remembered: Path | str | None = None, seen: Path | str | None = None):
        """
        :param learned: a file for what models say.  Without one it is forgotten with this object.
        :param remembered: the same for what was felt of things.
        :param seen: the same for how actions went, see :meth:`remember`.
        """
        self._seen = Learned(seen, sorts=("actions",), needs=("said", "runs"), error=SensorimotorError)
        self.memory = SensorimotorMemory(remembered)
        self._learned = Learned(learned, sorts=("actions",), needs=("found",), error=SensorimotorError)
        self._library = Learned(known.LIBRARY, sorts=("actions",), needs=("found",), error=SensorimotorError)

    def expect(
        self, action: str | type[Action], *, kind: str | None = None, cues: Mapping[str, float] | None = None, **things: typing.Any
    ) -> Action:
        """
        The phases of an action before it is done.

        :param action: ``PickingUp``, ``Placing``, ``Pouring`` or ``Carrying``, those that CRAM joins from them, such as ``Transporting``, also as CRAM calls them, or any other in plain words, such as "hang a towel on a hook", if it
            was learned or can be asked about.
        :param things: what plays each role: ``hand``, ``object``, ``support``, ``other_support``, ``tool``, ``goal`` or ``contents``.  A role that is left out stands for anything.
        :param kind: what kind of thing the object is, such as "Mug", so that what was felt of others of its kind can help.
        :param cues: what somebody takes properties of the object to be without touching it, such as ``{"weight": 0.3}``, in SI units.
        :raises NoSuchAction: if there are no phases for it.
        :raises NoSuchProperty: if a cue is for something that is no property.
        :raises ImpossibleValue: if no thing can have the value of a cue.
        """
        for name, value in (cues or {}).items():
            if not property_called(name).can_be(value):
                raise ImpossibleValue(property=name, value=value)
        expected = self._phases_of(action, things)
        expected.kind = kind
        thing = expected.things.get(Role.OBJECT)
        told = {} if thing is None else self._told_by_world(thing=thing)
        for event in (*expected.events, *expected.disturbances):
            for property in {*event.depends_on, *event.tells} if thing is not None else ():
                event.beliefs[property] = self.memory.believe(thing, property, kind=kind, cue=(cues or {}).get(property), told=told.get(property))
            if thing is not None:
                event.beliefs["pace"] = self.memory.believe(thing, pace_of(event.phase), kind=kind)
        return expected

    # %% Finding out, step by step

    def _described(self, *, action: str | type, things: Mapping[str, typing.Any]) -> Action:
        return self.expect(action, **things)

    def _name_known_by(self, *, action: str | type, participants: typing.Collection[str]) -> str:
        return self._name_of(action)

    def _participants_of(self, *, name: str) -> tuple[str, ...] | None:
        kind = known.class_of(name)
        if kind is None or not issubclass(kind, known.JoinedAction):
            entry = self._entry(name=name)
            if entry is None or _why_unusable(entry) or entry["answer"]["found"] != FOUND[0]:
                return None
        return (*Role, "kind", "cues")

    @property
    def _general_actions(self) -> tuple[str, ...]:
        return (*(each.__name__ for each in (*known.ACTIONS, *known.JOINED)), *known.WITHOUT_PHASES)

    @property
    def _actions_in_words(self) -> tuple[str, ...]:
        return tuple(each for each in self._learned["actions"] if known.class_of(each) is None)

    def _why_it_makes_no_sense(self, *, name: str) -> str | None:
        """As :meth:`~kr_systems.finding_out_actions.FindsOutActions._why_it_makes_no_sense`, for what touches nothing."""
        return known.reason_for_none(name)

    # %% Believing

    def _told_by_world(self, *, thing: typing.Any) -> Mapping[str, float]:
        """What the world says of a thing, by the property and in SI units.  This system knows no world, see the one in ``digital_twin``."""
        return {}

    def learn_from(self, action: Action) -> list[Remembered]:
        """Corrects what is remembered by an action that is over and was compared, for the next time.  It gives back what is new."""
        return self.memory.learn_from(action)

    def remember(self, action: Action) -> bool:
        """
        Keeps how an action went that is over and was compared, as evidence for or against the phases that it is said to have.

        :return: Whether it was kept.  It is not if nobody saw any of its events, if it is described in another way by now, or if it is joined from others.
        """
        name, run, said = action.name, Run.from_action(action), action.description
        if not run.came or said is None or said != self._entry(name=name)["answer"]:
            return False

        def with_this_run(before: dict[str, typing.Any] | None) -> dict[str, typing.Any]:
            runs = before["answer"]["runs"] if before is not None and before["answer"]["said"] == said else []
            return {"said": said, "runs": [*runs, run.to_json()]}

        self._seen.change(sort="actions", name=name, answer=with_this_run, model=OBSERVED)
        return True

    def runs_of(self, action: str | type[Action]) -> list[Run]:
        """How an action went so far, as long as it is still described as it was then."""
        name = self._name_of(action)
        entry, seen = self._entry(name=name), self._seen["actions"].get(name)
        if entry is None or seen is None or seen["answer"]["said"] != entry["answer"]:
            return []
        return [Run(**each) for each in seen["answer"]["runs"]]

    @staticmethod
    def _name_of(action: str | type[Action]) -> str:
        """An action has one name, however it was called."""
        kind = known.class_of(action)
        if kind is not None:
            return kind.__name__
        return " ".join((action if isinstance(action, str) else action.__name__).lower().split())

    def _entry(self, *, name: str) -> typing.Any:
        """What was learned counts more than what the system came with, unless it cannot be right."""
        learned, came_with = self._learned["actions"].get(name), self._library["actions"].get(name)
        return learned if came_with is None or (learned is not None and not _why_unusable(learned)) else came_with

    @property
    def unusable(self) -> dict[str, str]:
        """Why an answer that was learned is not used, by the name of its action.  Somebody changed the file, or there are new checks."""
        found = {name: _why_unusable(entry) for name, entry in self._learned["actions"].items()}
        return {name: why for name, why in found.items() if why}

    def _phases_of(self, action: str | type[Action], things: Mapping[str, typing.Any]) -> Action:
        roles = {Role(role.replace("_", " ")): thing for role, thing in things.items() if thing is not None}
        kind = known.class_of(action)
        name = action if isinstance(action, str) else action.__name__
        if kind is None and (why := known.reason_for_none(name)):
            known.no_action(name, why)
        if kind is not None and issubclass(kind, known.JoinedAction):
            return self._joined(kind, roles)
        return self._made(self._name_of(action), roles)

    def _joined(self, kind: type[known.JoinedAction], roles: dict[Role, typing.Any]) -> Action:
        """What puts a thing down that an earlier part has taken puts it on the other support, unless that is the same one."""
        first, other = roles.get(Role.SUPPORT), roles.get(Role.OTHER_SUPPORT)
        takes_it_away = known.PickingUp in kind.PARTS and (other is None or other is not first)
        if not takes_it_away:
            roles = {role: thing for role, thing in roles.items() if role is not Role.OTHER_SUPPORT}
        parts = [self._made(each.__name__, roles, put_on=Role.OTHER_SUPPORT if takes_it_away and each is known.Placing else Role.SUPPORT) for each in kind.PARTS]
        said_by = " and ".join(dict.fromkeys(each.said_by for each in parts))
        return join(action=kind(name=kind.__name__, things=roles, said_by=said_by), parts=parts)

    def _made(self, name: str, roles: dict[Role, typing.Any], *, put_on: Role = Role.SUPPORT) -> Action:
        """
        :param put_on: what to call the support that the answer speaks of.
        """
        kind = known.class_of(name)
        entry = self._entry(name=name)
        if entry is None and self._asking is not None and self._ask(name, None if kind is None else kind.ASKED_AS):
            entry = self._learned["actions"][name]
        if entry is None:
            known.no_action(name, self._asking.problems.get(name) if self._asking else None)
        if why := _why_unusable(entry):
            known.no_action(name, f"What is known of it cannot be right. {why}")
        said = read(entry["answer"])
        if said.found != FOUND[0]:
            known.no_action(name, f"{entry['model']} says that this is {said.found!r}.")
        made = build((kind or Action)(name=name, things=roles, said_by=entry["model"], description=entry["answer"]), said.put_on(put_on))
        hold_against(made, self.runs_of(name))
        return made

    def _ask(self, name: str, described_as: str | None) -> bool:
        answer = self._asking.put(PhasesOfAnAction(), AskedAction(name=name, described_as=described_as))
        if answer is not None:
            self._learned.note("actions", name, answer, self._asking.model.name)
            self._asking.learned.append(name)
        return answer is not None

    def ask_again(self, action: str | type[Action]) -> bool:
        """
        Has the model describe an action anew, also one that the system came with, and says whether there is a new answer.  Only inside of :meth:`asking`.
        """
        if self._asking is None:
            raise SensorimotorError("Nobody can be asked outside of `with system.asking(...)`.")
        kind = known.class_of(action)
        if kind is not None and issubclass(kind, known.JoinedAction):
            return all([self.ask_again(each) for each in kind.PARTS])
        return self._ask(self._name_of(action), None if kind is None else kind.ASKED_AS)

    def forget(self, action: str) -> bool:
        """Drops what was learned of an action, and says whether there was anything.  What the system came with then counts again."""
        kind = known.class_of(action)
        if kind is not None and issubclass(kind, known.JoinedAction):
            return any([self.forget(each.__name__) for each in kind.PARTS])
        return self._learned.forget("actions", self._name_of(action))

    @property
    def stored(self) -> list[Statement]:
        """Everything that is said of any known action, as the domain of a variable.  Roles stand for the things."""
        left_out = self.unusable.keys() - self._library["actions"].keys()
        names = [each for each in dict.fromkeys([*self._library["actions"], *self._learned["actions"]]) if each not in left_out]
        found = [name for name in names if self._entry(name=name)["answer"]["found"] == FOUND[0]]
        return [each for name in found for each in self._made(name, {}).everything]


def _why_unusable(entry: dict[str, typing.Any]) -> str:
    """Empty if nothing is wrong with it."""
    try:
        said = read(entry["answer"])
    except NoAnswer as error:
        return str(error)
    return " ".join(problems_of(said)) if said.found == FOUND[0] else ""
