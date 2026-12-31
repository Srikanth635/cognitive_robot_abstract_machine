"""
What things are used for, and what background knowledge has come to be used for.  Most of that is only kept, until some
condition reads it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import APPLICABLE_STATES
from kr_systems.knowledge_systems.frames.frame_classes.expressions import paths
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds
from kr_systems.knowledge_systems.frames.knowledge.suitability import Suited, suited_for

BACKGROUND = "background"


def use_of(knowledge: KnowledgeBase, kind: str, slot: str) -> str:
    """
    The frames with a condition that reads a slot of such a thing, or that it is advice for, or ``background`` if there are none.
    """
    readers = [
        frame
        for frame, expression, roles in _expressions(knowledge)
        for path in paths(expression)
        if len(path) > 1 and path[-1] == slot and _may_be(knowledge, kind, roles.get(path[0]))
    ]
    advised = _advised(knowledge, kind, slot)
    return ", ".join(dict.fromkeys((*readers, *advised))) or BACKGROUND


def _advised(knowledge: KnowledgeBase, kind: str, slot: str) -> Iterator[str]:
    """The actions that do what a slot tells how to do best: how careful to be matters for washing and rinsing."""
    states = {state for a in APPLICABLE_STATES.values() if slot in (*a.advice, a.unless) for state in a.states}
    if not states:
        return
    for name in knowledge.learned_actions:
        action = knowledge.action(name).described_by
        roles = {role.name: role.kind for role in action.roles}
        for change in action.after:
            role, _, state = change.slot.partition(".")
            if state in states and change.holds == "True" and _may_be(knowledge, kind, roles.get(role)):
                yield name


def _may_be(knowledge: KnowledgeBase, kind: str, role: str | None) -> bool:
    """Whether such a thing can play a role of that kind."""
    return role is not None and knowledge.knows(role) and knowledge.is_kind_of(kind, role)


def _expressions(knowledge: KnowledgeBase) -> Iterator[tuple[str, str, dict[str, str]]]:
    """Everything that is worked out for some frame, with the kinds of what plays its roles."""
    for name in knowledge.learned_actions:
        action = knowledge.action(name).described_by  # with everything it inherits
        roles = {role.name: role.kind for role in action.roles}
        for text in action.expressions:
            yield name, text, roles
    for name, event in knowledge.events.items():
        roles = {role.name: role.kind for role in event.roles}
        for text in (*(x.condition for x in event.expectations), *(p.given for p in event.possible if p.given)):
            yield name, text, roles
    for state in knowledge.states.values():
        for rule in state.rules:
            roles = {"target": rule.kind} | ({"partner": rule.partner} if rule.partner else {})
            for text in (rule.expectation.condition, *([rule.given] if rule.given else [])):
                yield state.class_name, text, roles
    for name, situation in knowledge.situations.items():
        for terminal in situation.terminals:
            if terminal.given:
                yield name, terminal.given, {"target": terminal.kind}


@dataclass(kw_only=True)
class Employment:
    """
    Which actions name which things.  An action that can be done to anything, such as picking up, says nothing about a
    thing and is left out.
    """

    knowledge: KnowledgeBase
    context: str | None = None
    _named: list[tuple[str, str, str, float]] = field(init=False, repr=False)
    """Action, role, the kind of thing that is named for it, and how usual that is."""
    _suited: list[tuple[str, str, Suited]] = field(init=False, repr=False)
    """Action, role, and what is of use for it although it is not usual."""

    def __post_init__(self) -> None:
        self._named = list(self._by_actions())
        actions = [action for action in self.knowledge.actions if not action.is_general]
        self._suited = [(a.__name__, role, each) for a in actions for role, each in suited_for(self.knowledge, a).items()]
        self._named += [(use.action, use.role, use.thing, use.confidence) for use in self.knowledge.learned_uses]

    def _by_actions(self) -> Iterator[tuple[str, str, str, float]]:
        for action in self.knowledge.actions:
            if action.is_general:
                continue
            slots = self.knowledge.slots(action, self.context)
            for role in role_kinds(action):
                usual = {n: sure for n, sure in slots[role].usual.items() if n} if role in slots else {}
                for name, confidence in usual.items():
                    if isinstance(name, str) and self.knowledge.knows(name):
                        yield action.__name__, role, name, confidence

    def of(self, kind: str) -> dict[tuple[str, str], float | None]:
        """The actions and roles in which such a thing is used, the most usual first, and those that it only suits last."""
        found: dict[tuple[str, str], float | None] = {}
        for action, role, name, confidence in self._named:
            if self.knowledge.is_kind_of(kind, name):
                found[action, role] = max(confidence, found.get((action, role), 0.0))
        for action, role, suited in self._suited:
            if (action, role) not in found and suited.takes(self.knowledge, kind):
                found[action, role] = None
        return dict(sorted(found.items(), key=lambda each: (each[1] is None, -(each[1] or 0.0), each[0])))
