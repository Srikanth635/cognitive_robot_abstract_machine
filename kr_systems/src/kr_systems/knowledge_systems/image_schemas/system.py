"""Where everything is asked for."""

from __future__ import annotations

import typing
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from kr_systems import Evidence, FindsOutActions, InUse, Learned, Statement, Unreadable

from kr_systems.knowledge_systems.image_schemas.actions import ACTIONS, NamedAction, action_called
from kr_systems.knowledge_systems.image_schemas.building import build
from kr_systems.knowledge_systems.image_schemas.checks import FOUND, problems_of, read
from kr_systems.knowledge_systems.image_schemas.events import Event
from kr_systems.knowledge_systems.image_schemas.following import Following, Run
from kr_systems.knowledge_systems.image_schemas.questions import AskedEvent, ScenesOfAnEvent
from kr_systems.knowledge_systems.image_schemas.schemas import LAWS, Law
from kr_systems.knowledge_systems.image_schemas.words import ImageSchemaError, NoSuchEvent

LIBRARY = Path(__file__).with_name("library.json")
"""What models have said about some events, unchanged."""


class ImageSchemas(FindsOutActions):
    """
    Says which image schemas an event has, scene by scene::

        system = ImageSchemas()
        pouring = system.imagine("pour milk from a carton into a mug", milk=milk, carton=carton.root, mug=mug.root)
        schema = variable(Containment, pouring.schemas)
        entity(schema).where(schema.container == mug.root)

    All of it is a hypothesis: a model said it.  Whoever acts decides what to do about it.
    """

    in_use = InUse(lambda: ImageSchemas())

    def __init__(self, learned: Path | str | None = None, seen: Path | str | None = None):
        """
        :param learned: a file for what models say.  Without one it is forgotten with this object.
        :param seen: a file for what was seen when events happened, see :meth:`remember`.
        """
        self._seen = Learned(seen, sorts=("events",), needs=("said", "runs"), error=ImageSchemaError)
        self._learned = Learned(learned, sorts=("events",), needs=("found",), error=ImageSchemaError)
        self._library = Learned(LIBRARY, sorts=("events",), needs=("found",), error=ImageSchemaError)

    def imagine(self, event: str | type, **things: typing.Any) -> Event:
        """
        The scenes of an event before it happens.

        :param event: what happens, in plain words, such as "pour milk from a carton into a mug", or an action such as "PickingUp", also as CRAM calls it.
            The class of any action of Coraplex can be given too, and then the model reads its description.
        :param things: what the participants are, by the names that the scenes use for them.  None is like leaving it out.  If a model is asked now, it is told to use these names.
            An event in plain words that is known with other names is then described once more with these, under a name of its own.
        :raises NoSuchEvent: if there are no scenes for it.
        :raises ImageSchemaError: if nobody of that name takes part.
        """
        action = action_called(event)
        named = {each.replace("_", " "): thing for each, thing in things.items() if thing is not None}
        name = self._name_known_by(action=event, participants=named)
        entry = self._entry(name=name)
        if entry is None and self._asking is not None and self._ask(name, tuple(named), action):
            entry = self._entry(name=name)
        if entry is None:
            why = self._asking.problems.get(name) if self._asking else None
            raise NoSuchEvent(f"There are no scenes for {event!r}. " + (why or "A model can be asked inside of `with system.asking(...)`."))
        return self._made(name, entry, named)

    # %% Finding out, step by step

    def _described(self, *, action: str | type, things: Mapping[str, typing.Any]) -> Event:
        return self.imagine(action, **things)

    def _name_known_by(self, *, action: str | type, participants: typing.Collection[str]) -> str:
        name, known = _called(action), action_called(action)
        return name if known is not None and known.roles else self._name_with(name=name, participants={*participants})

    def _participants_of(self, *, name: str) -> tuple[str, ...] | None:
        entry = self._entry(name=name)
        if entry is None or _why_unusable(entry) or (said := read(entry["answer"])).found != FOUND[0]:
            return None
        return tuple(said.participants)

    @property
    def _general_actions(self) -> tuple[str, ...]:
        return tuple(each.name for each in ACTIONS)

    @property
    def _actions_in_words(self) -> tuple[str, ...]:
        names = dict.fromkeys([*self._learned["events"], *self._library["events"]])
        return tuple(each for each in names if action_called(each) is None)

    # %% Asking once more

    def ask_again(self, event: str | type, *participants: str) -> bool:
        """Has the model describe an event anew, and says whether there is a new answer.  Only inside of :meth:`asking`."""
        if self._asking is None:
            raise ImageSchemaError("Nobody can be asked outside of `with system.asking(...)`.")
        return self._ask(_called(event), participants, action_called(event))

    def remember(self, following: Following) -> Run:
        """
        Keeps what was seen of an event one time.  From then on it is evidence for or against what was said of that event.  If the event is described in another way by now, it
        is not kept, since nobody looked for what is said now.
        """
        name, run, said = following.event.name, following.summary, following.event.description
        entry = self._entry(name=name)
        if entry is None or entry["answer"] != said:
            return run

        def with_this_run(before: dict[str, typing.Any] | None) -> dict[str, typing.Any]:
            runs = before["answer"]["runs"] if before is not None and before["answer"]["said"] == said else []
            return {"said": said, "runs": [*runs, asdict(run)]}

        self._seen.change(sort="events", name=name, answer=with_this_run, model=run.source)
        return run

    def runs_of(self, event: str | type) -> list[Run]:
        """What was seen of an event, as long as it is still described as it was then."""
        name = _called(event)
        entry, seen = self._entry(name=name), self._seen["events"].get(name)
        return [Run(**each) for each in seen["answer"]["runs"]] if seen is not None and entry is not None and seen["answer"]["said"] == entry["answer"] else []

    def reconsider(self, event: str | type) -> bool:
        """
        Shows the model what was said of an event and what was seen since, and has it decide whether the description is wrong or something went wrong.  Only inside of
        :meth:`asking`.

        :return: whether the event is described in another way now.  That has not been seen yet, so it starts without evidence.  If only the words differ, the
            description stays, and so does what was seen of it.
        :raises ImageSchemaError: if there was no usable answer.
        """
        if self._asking is None:
            raise ImageSchemaError("Nobody can be asked outside of `with system.asking(...)`.")
        name, runs = _called(event), self.runs_of(event)
        if not runs:
            raise ImageSchemaError(f"Nobody has seen {name!r} yet, so there is nothing to reconsider.")
        described = self.imagine(name)
        before = "\n".join([f"Said by {described.said_by}:", *map(str, described.scenes), "Seen:", *(f"{number}. {run}" for number, run in enumerate(runs, 1))])
        answer = self._answer(name, tuple(described.participants), action_called(event), before)
        if answer is None:
            raise ImageSchemaError(f"{name!r} was not reconsidered. {self._asking.problems.get(name, '')}")
        if _without_words(answer) == _without_words(self._entry(name=name)["answer"]):
            return False
        self._keep(name, answer)
        return True

    def forget(self, event: str | type) -> bool:
        """Drops what was learned of an event, and says whether there was anything.  What the system came with then counts again."""
        return self._learned.forget("events", _called(event))

    @property
    def events(self) -> list[Event]:
        """Every known event, with names in the place of things."""
        names = dict.fromkeys([*self._library["events"], *self._learned["events"]])
        left_out = self.unusable.keys() - self._library["events"].keys()
        entries = {each: self._entry(name=each) for each in names if each not in left_out}
        return [self._made(name, entry, {}) for name, entry in entries.items() if entry["answer"]["found"] == FOUND[0]]

    @property
    def unusable(self) -> dict[str, str]:
        """Why an entry that was learned is not used, by the name of its event.  Somebody changed the file, or there are new checks."""
        found = {name: _why_unusable(entry) for name, entry in self._learned["events"].items()}
        return {name: why for name, why in found.items() if why}

    @property
    def laws(self) -> tuple[Law, ...]:
        """What holds of every event."""
        return LAWS

    @property
    def stored(self) -> list[Statement]:
        """Everything that is said of any known event, and the laws, as the domain of a variable."""
        return [*(each for event in self.events for each in event.everything), *self.laws]

    def _name_with(self, *, name: str, participants: set[str]) -> str:
        """
        Under which name an event is known whose participants are called like this.  Nobody can tell from the names alone who takes the place of whom, so a description with other
        names is left as it is.
        """

        def has_all(entry: dict[str, typing.Any]) -> bool:
            return bool(_why_unusable(entry)) or entry["answer"]["found"] != FOUND[0] or participants <= {*read(entry["answer"]).participants}

        known = self._entry(name=name)
        if known is None or has_all(known):
            return name
        others = (each for each, entry in self._learned["events"].items() if each.startswith(f"{name} (") and has_all(entry))
        return next(others, name if self._asking is None else f"{name} ({', '.join(sorted(participants))})")

    def _entry(self, *, name: str) -> typing.Any:
        """What was learned counts more than what the system came with, unless it cannot be right."""
        learned, came_with = self._learned["events"].get(name), self._library["events"].get(name)
        return learned if came_with is None or (learned is not None and not _why_unusable(learned)) else came_with

    def _made(self, name: str, entry: typing.Any, things: dict[str, typing.Any]) -> Event:
        if why := _why_unusable(entry):
            raise NoSuchEvent(f"What is known of {name!r} cannot be right. {why}")
        said = read(entry["answer"])
        if said.found != FOUND[0]:
            raise NoSuchEvent(f"There are no scenes for {name!r}: {entry['model']} says that this is {said.found!r}.")
        if unknown := [each for each in things if each not in said.participants]:
            raise ImageSchemaError(f"Nobody called {', '.join(unknown)} takes part in {name!r}, only {', '.join(said.participants)}.")
        made = build(name, said, things, entry["model"])
        made.description = entry["answer"]
        for run in _runs_that_count(self.runs_of(name)):
            _hold_against(made, run)
        return made

    def _ask(self, name: str, participants: tuple[str, ...], action: NamedAction | None) -> bool:
        if (answer := self._answer(name, participants, action)) is None:
            return False
        self._keep(name, answer)
        return True

    def _answer(self, name: str, participants: tuple[str, ...], action: NamedAction | None, before: str | None = None) -> typing.Any:
        about = AskedEvent(name=name, participants=participants, before=before)
        if action is not None:  # it is always about the same roles, whoever plays them
            about = AskedEvent(name=name, participants=action.roles or participants, described_as=action.asked_as, before=before)
        return self._asking.put(ScenesOfAnEvent(), about)

    def _keep(self, name: str, answer: typing.Any) -> None:
        self._learned.note("events", name, answer, self._asking.model.name)
        self._asking.learned.append(name)


def _without_words(answer: typing.Any) -> typing.Any:
    """What an answer says, whatever words it has for the scenes and in whatever order it names what happens at the same time."""
    if isinstance(answer, dict):
        return {key: _without_words(value) for key, value in answer.items() if key != "words"}
    if isinstance(answer, list) and not any(isinstance(each, dict) and "words" in each for each in answer):
        return sorted(map(_without_words, answer), key=repr)
    return [_without_words(each) for each in answer] if isinstance(answer, list) else answer


def _why_unusable(entry: dict[str, typing.Any]) -> str:
    """Empty if nothing is wrong with it."""
    try:
        said = read(entry["answer"])
    except Unreadable as error:
        return str(error)
    return " ".join(problems_of(said)) if said.found == FOUND[0] else ""


def _runs_that_count(runs: list[Run]) -> list[Run]:
    """
    A run that does not end as described went wrong, and says little about how the event goes.  So it counts only as long as not more runs ended as described.  Runs of a real
    robot and simulated ones are weighed apart.
    """
    counting = []
    for is_simulation in (False, True):
        alike = [each for each in runs if each.is_simulation is is_simulation]
        good = [each for each in alike if each.ended_as_described]
        counting += good if 2 * len(good) > len(alike) else alike
    return counting


def _hold_against(event: Event, run: Run) -> None:
    for scene in event.scenes:
        if scene.number + 1 in run.undecided:
            continue
        seen = scene.number + 1 in run.seen
        scene.evidence.append(Evidence(agrees=seen, what=f"the world {'looked' if seen else 'never looked'} like it", source=run.source, is_simulation=run.is_simulation))
    for schema in event.scenes[-1].relations:
        if str(schema) in (*run.at_the_end, *run.missing):
            holds = str(schema) in run.at_the_end
            schema.evidence.append(Evidence(agrees=holds, what=f"at the end {schema} {'held' if holds else 'did not hold'}", source=run.source, is_simulation=run.is_simulation))


def _called(event: str | type) -> str:
    """An action has one name, however it was called.  Of an event in plain words, neither capitals and spaces nor what ends the sentence matter."""
    if (action := action_called(event)) is not None:
        return action.name
    return " ".join(str(event).lower().split()).rstrip(" .!?")
