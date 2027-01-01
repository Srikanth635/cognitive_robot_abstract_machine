"""Where everything is asked for."""

from __future__ import annotations

import dataclasses
import functools
import json
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path

from kr_systems import NOT_KNOWN, FindsOutActions, InUse, Learned, NotKnown, Statement

from kr_systems.knowledge_systems.causal.actions import ACTIONS, JOINED, JoinedAction, NamedAction, action_called, joined_called
from kr_systems.knowledge_systems.causal.building import build
from kr_systems.knowledge_systems.causal.causal_model import CausalModel
from kr_systems.knowledge_systems.causal.checks import FOUND, Said, problems_of, read
from kr_systems.knowledge_systems.causal.questions import AskedAction, CausesOfAnAction, form_problems
from kr_systems.knowledge_systems.causal.revising import AskedRevision, Happened, RevisedCauses, WhatHappened, can_explain
from kr_systems.knowledge_systems.causal.runs import Run, RunBook, Runs
from kr_systems.knowledge_systems.causal.scales import Quantity, Scale, readable_scales
from kr_systems.knowledge_systems.causal.sequences import LinksBetweenSteps, Step, Steps, joined, links_of_steps, usual_label
from kr_systems.knowledge_systems.causal.situations import Situation
from kr_systems.knowledge_systems.causal.words import CausalError, NoSuchModel, Role, SourceOfNumber

LIBRARY = Path(__file__).with_name("library.json")
"""What models have said about some actions.  It only saves asking for them again."""


class CausalSystem(FindsOutActions):
    """
    Says what makes an action turn out as it does::

        system = CausalSystem()
        pouring = system.model_of("PouringAction", object=carton.root, goal=mug.root)
        pouring.what_if(tilt_speed="fast")                     # what would happen?
        [time] = pouring.explain(tilt_speed="fast", contents_spilled="yes")
        time.causes_of("contents_spilled")                     # why did it happen?
        time.remedies                                          # what to do otherwise?

        system.what_happened("Pouring", "the carton was wet and slipped, and milk went on the table")      # the same in words
        system.sequence(("PickingUp", {"object": "mug"}), ("Carrying", {"object": "mug"}))                 # causes in an earlier action

    All of it is a hypothesis: a model said how things act on each other.  What follows from that is worked out and not asked.  Whoever acts decides what to do about it.
    """

    in_use = InUse(lambda: CausalSystem())

    def __init__(self, learned: Path | str | None = None, library: Path | str | None = LIBRARY):
        """
        :param learned: a file for what models say.  Without one it is forgotten with this object.  Runs, and what steps of a sequence have to do with each other, are in two more files
            beside it.
        :param library: answers from before, which count until there are others.  None to begin with nothing.
        """
        self._learned = Learned(learned, sorts=("actions", "earlier"), needs=("found",), sets_damaged_aside=True, error=CausalError)
        self._library = Learned(library, sorts=("actions",), needs=("found",), error=CausalError)
        self._scales = Learned(None if library is None else Path(__file__).with_name("scales.json"), sorts=("scales",), error=CausalError)
        self._known_links = Learned(None if library is None else Path(__file__).with_name("links.json"), sorts=("links",), needs=("links",), error=CausalError)
        self._links = Learned(_beside(learned, "links"), sorts=("sequences",), needs=("links",), sets_damaged_aside=True, error=CausalError)
        self._runs = RunBook(Learned(_beside(learned, "runs"), sorts=("runs",), needs=("action", "observed"), sets_damaged_aside=True, error=CausalError))

    def model_of(self, action: str, **things: typing.Any) -> CausalModel:
        """
        What makes an action or an event turn out as it does.

        :param action: what happens, in plain words, such as "stack a bowl on another bowl", or an action such as "Pouring", also as CRAM calls it.
        :param things: what the participants are, by the names that the causal model uses for them.  If a model is asked now, it is told to use these names.
        :raises NoSuchModel: if nothing is known of it.
        :raises CausalError: if nobody of that name takes part.
        """
        if (whole := joined_called(action)) is not None:
            return self._joined(whole=whole, things={each.replace("_", " "): thing for each, thing in things.items()})
        name, known = _called(action), action_called(action)
        named = {each.replace("_", " "): thing for each, thing in things.items()}
        entry = self._entry(name=name)
        if entry is None and self._asking is not None and self._ask(name, tuple(named), known):
            entry = self._entry(name=name)
        if entry is None:
            why = self._asking.problems.get(name) if self._asking else None
            if name in (unusable := self.unusable):
                raise NoSuchModel(f"What is known of {name!r} cannot be right. {unusable[name]}")
            raise NoSuchModel(f"There is no causal model of {action!r}. " + (why or "A model can be asked inside of `with system.asking(...)`."))
        return self._made(name, entry, named)

    # %% Finding out, step by step

    def _described(self, *, action: str | type, things: Mapping[str, typing.Any]) -> CausalModel:
        return self.model_of(action if isinstance(action, str) else action.__name__, **things)

    def _name_known_by(self, *, action: str | type, participants: typing.Collection[str]) -> str:
        called = action if isinstance(action, str) else action.__name__
        return whole.name if (whole := joined_called(called)) is not None else _called(called)

    def _participants_of(self, *, name: str) -> tuple[str, ...] | None:
        if (whole := joined_called(name)) is not None:
            return whole.roles
        entry = self._entry(name=name)
        if entry is None or entry["answer"]["found"] != FOUND[0]:
            return None
        return tuple(entry["answer"]["participants"])

    @property
    def _general_actions(self) -> tuple[str, ...]:
        return tuple(each.name for each in (*ACTIONS, *JOINED))

    @property
    def _actions_in_words(self) -> tuple[str, ...]:
        names = dict.fromkeys([*self._learned["actions"], *self._library["actions"]])
        return tuple(each for each in names if action_called(each) is None)

    # %% Asking once more

    def ask_again(self, action: str, *participants: str, consider: Sequence[str] = ()) -> bool:
        """
        Has a language model describe an action anew, and says whether there is a new answer.  Only inside of :meth:`asking`.

        :param consider: what the robot can set or see, such as the parameters of a designator.  The model says which of it matters, and uses these names for it.
        """
        self._needs_a_model()
        return self._ask(_called(action), participants, action_called(action), tuple(consider))

    # Learning from what happened ----------------------------------------------------------------------

    def what_happened(self, action: str, words: str, *, source: str = "a person", is_simulation: bool = False, **known: str) -> list[Situation]:
        """
        What may have caused what somebody tells in words.  A language model says what the words mean for the variables of the causal model.  If something in them has no variable, or
        cannot come about by the mechanisms, it is asked to revise the model.  The causes themselves are worked out from that, as always.  The run is kept.  Only inside of
        :meth:`asking`.

        :param is_simulation: whether it was only simulated.
        :param known: what is known by the names of variables already.
        :return: as for :meth:`~kr_systems.knowledge_systems.causal.causal_model.CausalModel.explain`.  Empty if nobody could explain it, and ``asked.problems`` says why.
        """
        self._needs_a_model()
        model = self.model_of(action)
        seen = model.values_from(known)
        entry = self._entry(name=model.name)
        about = Happened(action=model.name, words=words, known=seen, said=read(entry["answer"]))
        if (data := self._asking.put(WhatHappened(), about)) is None:
            return []
        meant = WhatHappened().read(about, data)
        seen |= meant.observed
        run = Run(observed=seen, source=source, noticed=words, is_simulation=is_simulation)
        if meant.missing or not can_explain(about.said, seen):
            if self._revise(model.name, run, meant.missing):
                model = self.model_of(action)
                about = Happened(action=model.name, words=words, known=seen, said=read(self._entry(name=model.name)["answer"]))
                if (data := self._asking.put(WhatHappened(), about)) is not None:  # there may be words for more of it now
                    seen |= WhatHappened().read(about, data).observed
                    run = Run(observed=seen, source=source, noticed=words, is_simulation=is_simulation)
        model.runs.add(run)
        return model.explain(**{name: value for name, value in seen.items()})

    def revise(self, action: str) -> bool:
        """
        Has a language model change what it said, if runs speak against it.  The new answer has to pass the same checks, explain everything that the old one could, and explain more.
        The old one is kept beside it.  Only inside of :meth:`asking`.

        :return: whether there is a new answer.
        """
        self._needs_a_model()
        return self._revise(self.model_of(action).name, None, ())

    def _revise(self, name: str, newest: Run | None, missing: tuple[str, ...]) -> bool:
        """
        :param newest: What just happened, if that is why.
        :param missing: What was told and has no variable.
        :return: Whether there is a new answer.
        """
        entry, runs = self._entry(name=name), self._runs_of(name)
        known = action_called(name)
        about = AskedRevision(
            name=name,
            participants=tuple(entry["answer"]["participants"]),
            described_as=known and known.asked_as,
            earlier=entry["answer"],
            runs=(*runs, *([newest] if newest else [])),
            newest=newest,
            missing=missing,
        )
        if newest is None and not self._made(name, entry, {}).contradicted:
            return False
        if (answer := self._asking.put(RevisedCauses(), about)) is None:
            return False
        self._learned.note("earlier", f"{name} until {entry['when']}", entry["answer"], entry["model"])
        self._learned.note("actions", name, answer, self._asking.model.name)
        self._asking.learned.append(name)
        return True

    def earlier(self, action: str) -> list[CausalModel]:
        """What was said of an action before it was revised, the oldest first."""
        name = _called(action)
        entries = [entry for key, entry in self._learned["earlier"].items() if key.startswith(f"{name} until ") and not _why_unusable(entry=entry)]
        return [self._made(name, each, {}) for each in sorted(entries, key=lambda each: each["when"])]

    # Several actions ----------------------------------------------------------------------------------

    def sequence(self, *steps: str | tuple[str, Mapping[str, typing.Any]]) -> CausalModel:
        """
        One causal model of several actions, one after the other, so that the cause of a failure can be found in an earlier action.  Its variables have the name of the step in front,
        such as ``carrying_grip_firmness``.

        :param steps: actions, each with what takes part in it if that is known, by the names that its causal model uses.
        :raises NoSuchModel: if a step is not known, or nobody has said what the steps have to do with each other.
        """
        if len(steps) < 2:
            raise CausalError("A sequence has at least two steps.")
        return self._sequence(steps=steps)

    def _joined(self, *, whole: JoinedAction, things: Mapping[str, typing.Any]) -> CausalModel:
        """:raises CausalError: if somebody takes part in none of its steps."""
        if unknown := [each for each in things if each not in whole.roles]:
            raise CausalError(f"Nobody called {', '.join(unknown)} takes part in {whole.name!r}, only {', '.join(whole.roles)}.")
        return self._sequence(steps=[(each, whole.things_in(each, things=things)) for each in whole.parts], name=whole.name)

    def _sequence(self, *, steps: Sequence[str | tuple[str, Mapping[str, typing.Any]]], name: str | None = None) -> CausalModel:
        """:param name: what it is called as a whole.  Without one it is called by its steps."""
        made: list[Step] = []
        for number, each in enumerate(steps, 1):
            action, things = (each, {}) if isinstance(each, str) else each
            model = self.model_of(action, **things)
            label = usual_label(action=model.name) if action_called(action) else f"step {number}"
            if any(label == other.label for other in made):
                label = f"{label} {number}"
            things = {role.replace("_", " "): str(getattr(thing, "name", thing)) for role, thing in things.items()}
            made.append(Step(label=label, action=model.name, things=things, said=read(self._entry(name=model.name)["answer"])))
        about, contract = tuple(made), LinksBetweenSteps()
        subject = contract.subject(about)
        name = name or subject
        entry = self._links["sequences"].get(subject)
        if entry is None or contract.broken(about, entry["answer"]) or contract.check(about, contract.read(about, entry["answer"])):  # a step may have been revised since
            entry = None
            if (known := self._links_from_library(steps=about)) is not None:
                entry = known
            elif self._asking is not None and (answer := self._asking.put(contract, about)) is not None:
                entry = self._links.note("sequences", subject, answer, self._asking.model.name)
                self._asking.learned.append(subject)
        if entry is None:
            why = self._asking.problems.get(subject) if self._asking else None
            raise NoSuchModel(f"Nobody has said what these have to do with each other: {subject}. " + (why or "A model can be asked inside of `with system.asking(...)`."))
        scales = {step.named(each): scale for step in made for each, scale in self._scales_of(name=step.action, said=step.said).items()}
        real = {f"{step.label} {role.replace('_', ' ')}": thing for step, each in zip(made, steps, strict=True) if not isinstance(each, str) for role, thing in each[1].items()}
        runs = self._runs.of(name, also=lambda run: self._to_steps(about, run))
        return self._asked_about_in_world(model=build(name, joined(about, contract.read(about, entry["answer"])), real, entry["model"], runs, scales))

    def _links_from_library(self, *, steps: Steps) -> dict[str, typing.Any] | None:
        """
        Joins what is known of each two of the steps.  What the closest earlier step leaves behind counts.

        :return: an entry as if somebody had been asked.  None if two steps are not about the same object, or nothing is known of one step and those before it.
        """
        if len({step.things.get("object", "object") for step in steps if "object" in step.said.participants}) > 1:
            return None
        links: dict[str, typing.Any] = {}
        said_by: dict[str, None] = {}
        for number, step in enumerate(steps[1:], 1):
            found = [self._known_links["links"].get(f"{each.action}, then {step.action}") for each in reversed(steps[:number])]
            if not any(found):
                return None
            for earlier, entry in zip(reversed(steps[:number]), found, strict=True):
                if entry is None:
                    continue
                said_by[entry["model"]] = None
                for link in links_of_steps(links=entry["answer"]["links"], steps=(earlier, step)):
                    links.setdefault(link["effect"], link)
        answer = {"links": [*links.values()]}
        contract = LinksBetweenSteps()
        if contract.check(steps, contract.read(steps, answer)):
            return None
        return {"model": " and ".join(said_by), "answer": answer}

    def _to_steps(self, steps: Steps, run: Run) -> None:
        """What a run of a sequence shows of each step counts for that action too."""
        for step in steps:
            names = {step.named(each.name): each.name for each in step.said.variables}
            if seen := {names[name]: value for name, value in run.observed.items() if name in names}:
                self._runs_of(step.action).add(dataclasses.replace(run, observed=seen))

    def _runs_of(self, action: str) -> Runs:
        return self._runs.of(action)

    def _needs_a_model(self) -> None:
        if self._asking is None:
            raise CausalError("Nobody can be asked outside of `with system.asking(...)`.")

    def forget(self, action: str) -> bool:
        """Drops what was learned of an action, and says whether there was anything.  What the system came with then counts again."""
        return self._learned.forget("actions", _called(action))

    @property
    def models(self) -> list[CausalModel]:
        """The causal model of every known action, with names in the place of things."""
        names = dict.fromkeys([*self._library["actions"], *self._learned["actions"]])
        entries = {each: entry for each in names if (entry := self._entry(name=each)) is not None}
        return [self._made(name, entry, {}) for name, entry in entries.items() if entry["answer"]["found"] == FOUND[0]]

    @property
    def stored(self) -> list[Statement]:
        """Every known causal model with its variables and mechanisms, as the domain of a variable."""
        return [each for model in self.models for each in model.everything]

    @property
    def unusable(self) -> dict[str, str]:
        """Why an answer that was learned is not used, by the name of its action.  Somebody changed the file, or there are new checks."""
        found = {name: _why_unusable(entry=entry) for name, entry in self._learned["actions"].items()}
        found |= {name: "It does not say what was found, or who said it." for name in self._learned.damaged["actions"]}
        return {name: why for name, why in found.items() if why}

    @property
    def unusable_runs(self) -> dict[str, typing.Any]:
        """What the file of the runs holds that is no run, by its key."""
        return self._runs.unusable

    def _entry(self, *, name: str) -> typing.Any:
        """What was learned counts more than what the system came with, unless it cannot be right.  None if there is nothing that can be used."""
        entries = (stored["actions"].get(name) for stored in (self._learned, self._library))
        return next((each for each in entries if each is not None and not _why_unusable(entry=each)), None)

    def _made(self, name: str, entry: typing.Any, things: dict[str, typing.Any]) -> CausalModel:
        said = read(entry["answer"])
        if said.found != FOUND[0]:
            raise NoSuchModel(f"There is no causal model of {name!r}: {entry['model']} says that this is {said.found!r}.")
        if unknown := [each for each in things if each not in said.participants]:
            raise CausalError(f"Nobody called {', '.join(unknown)} takes part in {name!r}, only {', '.join(said.participants)}.")
        model = build(name, said, things, entry["model"], self._runs_of(name), self._scales_of(name=name, said=said))
        if (known := action_called(name)) is not None:
            model.signs = {mishap: shown for mishap, shown in known.signs.items() if all(value in model.equations.values.get(each, ()) for each, value in shown.items())}
        return self._asked_about_in_world(model=model)

    def _scales_of(self, *, name: str, said: Said) -> dict[str, Scale]:
        """Those whose words the model still uses."""
        values = {each.name: {*each.values} for each in said.variables}
        return {each: scale for each, scale in readable_scales(entry=self._scales["scales"].get(name)).items() if {*scale.starts} <= values.get(each, set())}

    def _asked_about_in_world(self, *, model: CausalModel) -> CausalModel:
        """Notes what the world says of those who take part."""
        for thing in model.participants.values():
            for quantity in dict.fromkeys(each.scale.quantity for each in model.variables if each.scale is not None and each.about is thing and each.role is Role.GIVEN):
                number = self._told_by_world(thing=thing, quantity=quantity)
                if number is not NOT_KNOWN:
                    model.tell(quantity=quantity, number=number, source=SourceOfNumber.WORLD, thing=thing)
        return model

    def _told_by_world(self, *, thing: typing.Any, quantity: Quantity) -> float | NotKnown:
        """What is measured of a thing.  Nobody is asked here, see :mod:`kr_systems.knowledge_systems.causal.digital_twin`."""
        return NOT_KNOWN

    def _ask(self, name: str, participants: tuple[str, ...], action: NamedAction | None, consider: tuple[str, ...] = ()) -> bool:
        about = AskedAction(name=name, participants=participants, consider=consider)
        if action is not None:  # it is always about the same roles, whoever plays them
            about = dataclasses.replace(about, participants=action.roles, described_as=action.asked_as)
        answer = self._asking.put(CausesOfAnAction(), about)
        if answer is not None:
            self._learned.note("actions", name, answer, self._asking.model.name)
            self._asking.learned.append(name)
        return answer is not None


def _why_unusable(*, entry: dict[str, typing.Any]) -> str:
    """
    :param entry: what is kept of an action.
    :return: What is wrong with it.  Empty if nothing is.
    """
    return _problems_in(json.dumps(entry["answer"]))


@functools.lru_cache(maxsize=256)
def _problems_in(answer: str) -> str:
    """
    To check an answer takes longer than to make a model of it, so each is checked once.

    :param answer: what is kept, written as JSON.
    """
    data = json.loads(answer)
    if problems := form_problems(data=data):
        return " ".join(problems)
    said = read(data)
    return " ".join(problems_of(said)) if said.found == FOUND[0] else ""


def _called(action: str) -> str:
    """An action has one name, however it was called."""
    if (known := action_called(action)) is not None:
        return known.name
    return " ".join(action.lower().split())


def _beside(learned: Path | str | None, what: str) -> Path | None:
    return None if learned is None else Path(learned).with_suffix(f".{what}.json")
