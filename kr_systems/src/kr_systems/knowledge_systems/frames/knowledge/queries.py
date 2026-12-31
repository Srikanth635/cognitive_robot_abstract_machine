"""
Questions to the knowledge base, for people and programs:

* ``Vessel where width < 80 and has_handle == False``: kinds of things, by what is typical of them
* ``actions that make Surface.clean true``: what brings something about, or
  ``events that make Surface.clean false``
* ``facts that are disputed``: what a language model said, by how far it can be relied on, or
  ``facts by claude-opus-5-6``: by who said it, or ``facts that are doubtful``: what is unlike similar things
* ``kinds``, ``actions``, ``events``, ``states``, ``situations``, ``stories``, ``rooms``: everything of one sort
"""

from __future__ import annotations

import re
import typing

from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.expressions import evaluate, paths
from kr_systems.knowledge_systems.frames.frame_classes.frame import UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.generated import Goal
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.checks import brings_about
from kr_systems.knowledge_systems.frames.knowledge.doubting import Doubts
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim, Trust


class QueryError(FrameError):
    """The question makes no sense, or is about something that is not known."""


def find(knowledge: KnowledgeBase, question: str, context: str = "somewhere") -> list[str]:
    """
    The names of the frames that answer a question.

    :raises QueryError: if it cannot be understood.
    """
    question = question.strip().rstrip("?")
    if question in ("kinds", "actions", "events", "states", "situations", "stories", "rooms"):
        return _everything(knowledge)[question]
    if match := re.fullmatch(r"(actions|events) that make (\w+)\.(\w+) (true|false)", question, re.IGNORECASE):
        what, kind, slot, value = match.groups()
        goal = Goal(kind=_known(knowledge, kind), slot=slot, value=value.lower() == "true")
        return actions_for(knowledge, goal) if what.lower() == "actions" else events_for(knowledge, goal)
    if match := re.fullmatch(r"facts that are (\w+)", question):
        if match[1] == "doubtful":
            return [f"{doubt.frame}.{doubt.slot}" for doubt in Doubts(knowledge).all()]
        if match[1] not in [trust.value for trust in Trust]:
            raise QueryError(f"A fact is {', '.join(trust.value for trust in Trust)} or doubtful, but not {match[1]}.")
        return facts(knowledge, lambda frame, claim: _trust(knowledge, frame, claim).value == match[1])
    if match := re.fullmatch(r"facts by (.+)", question):
        return facts(knowledge, lambda _, claim: claim.by == match[1])
    if match := re.fullmatch(r"(\w+)(?: where (.+))?", question):
        return kinds_where(knowledge, match[1], match[2], context)
    raise QueryError(f"I do not understand the question {question!r}.")


def facts(knowledge: KnowledgeBase, wanted: typing.Callable[[str, Claim], bool]) -> list[str]:
    """What a language model said, as frame and slot."""
    return [
        f"{frame}.{claim.slot}"
        for frame, claims in knowledge.claims.items()
        for claim in claims
        if wanted(frame, claim)
    ]


def _trust(knowledge: KnowledgeBase, frame: str, claim: Claim) -> Trust:
    return knowledge.trust(knowledge.any_frame(frame), claim.slot) or claim.trust


def kinds_where(knowledge: KnowledgeBase, general: str, condition: str | None, context: str) -> list[str]:
    """Special cases of a kind for which a condition over their slots typically holds, as far as that is known."""
    general = _known(knowledge, general)
    kinds = [kind for kind in knowledge.kinds if knowledge.is_kind_of(kind.__name__, general)]
    if condition is None:
        return [kind.__name__ for kind in kinds]
    slots = {name for kind in kinds for name in knowledge.slots(kind)}
    for path in paths(condition):
        if path[0] not in slots:
            raise QueryError(f"No {general} has a slot {path[0]}.")
    imagination = Imagination(knowledge=knowledge, context=context)
    found = []
    for kind in kinds:
        try:
            if evaluate(condition, imagination.the(kind.__name__, kind)):
                found.append(kind.__name__)
        except UnknownValue:
            continue
    return found


def actions_for(knowledge: KnowledgeBase, goal: Goal) -> list[str]:
    """Known actions that bring something about.  Nobody is asked for a new one."""
    kind = _with_slot(knowledge, goal)
    return [a.__name__ for a in knowledge.actions if not a.is_general and brings_about(a, goal, kind)]


def events_for(knowledge: KnowledgeBase, goal: Goal) -> list[str]:
    """Events that do something to a thing, or may do it."""
    described = [new for frames in (knowledge.events, knowledge.states) for d in frames.values() for new in d.new_slots]
    if not any(new.name == goal.slot for new in described):
        _with_slot(knowledge, goal)
    found = []
    for name, event in knowledge.events.items():
        kinds = {role.name: role.kind for role in event.roles} | {"origin": "Surface"}
        done = [(e.slot, e.becomes) for e in event.transition.changes] + [
            (p.slot, str(p.becomes)) for p in event.possible
        ]
        for path, value in done:
            role, _, slot = path.partition(".")
            concerns = knowledge.is_kind_of(goal.kind, kinds[role]) or knowledge.is_kind_of(kinds[role], goal.kind)
            if (slot, value) == (goal.slot, str(goal.value)) and concerns:
                found.append(name)
                break
    return found


def _everything(knowledge: KnowledgeBase) -> dict[str, list[str]]:
    return {
        "kinds": [kind.__name__ for kind in knowledge.kinds],
        "actions": [action.__name__ for action in knowledge.actions],
        "events": list(knowledge.events),
        "states": list(knowledge.states),
        "situations": list(knowledge.situations),
        "stories": list(knowledge.stories),
        "rooms": list(knowledge.scenes),
    }


def _known(knowledge: KnowledgeBase, name: str) -> str:
    name = knowledge.canonical(name)
    if not knowledge.knows(name):
        raise QueryError(f"I know no {name}.")
    return name


def _with_slot(knowledge: KnowledgeBase, goal: Goal) -> typing.Any:
    kind = knowledge.kind(goal.kind)
    if goal.slot not in knowledge.slots(kind):
        raise QueryError(f"A {goal.kind} has no slot {goal.slot}.")
    return kind
