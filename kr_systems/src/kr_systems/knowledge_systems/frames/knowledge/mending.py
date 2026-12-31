"""
Which actions make a condition true.  Nobody has to list them: an action whose frame afterwards says that its destination is where the
target is, puts anything anywhere.  So this is read from the frames before and after of every action that is known or on file.
"""

from __future__ import annotations

import itertools
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.expressions import requirement
from kr_systems.knowledge_systems.frames.frame_classes.generated import Argument, RepairBy
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Transition
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase

ROBOT, TARGET, PLACE = "robot", "target", "location"
WHERE_THINGS_ARE = "Surface"


@dataclass(frozen=True, kw_only=True)
class Way:
    """An action as far as it is of interest here: who takes part, and what is different afterwards."""

    name: str
    kinds: dict[str, str]
    transition: Transition

    def binding(self, slot: str, held: str) -> dict[str, str] | None:
        """Who has to play its roles so that a slot of a thing holds something afterwards, or None if it never does."""
        owner, _, name = slot.partition(".")
        for effect in self.transition.changes:
            role, _, changed = effect.slot.partition(".")
            if changed != name:
                continue
            other, _, inner = effect.becomes.partition(".")
            if effect.becomes in self.kinds and held not in ("True", "False"):
                bound = {role: owner, effect.becomes: held}
            elif effect.becomes == held:
                bound = {role: owner}
            elif other in self.kinds and inner and held.endswith(f".{inner}"):
                bound = {role: owner, other: held.removesuffix(f".{inner}")}
            else:
                continue
            if TARGET not in self.kinds:
                bound[TARGET] = ROBOT
            if TARGET in bound and bound.get(ROBOT, ROBOT) == ROBOT:
                return bound
        return None

    def seen_by(self, bound: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
        """What has to hold before it, and what holds after it, in terms of those who play its roles."""

        def translated(path: str) -> str | None:
            first, dot, rest = path.partition(".")
            if first not in self.kinds and first != ROBOT:
                return path
            player = ROBOT if first == ROBOT else bound.get(first)
            return player and player + dot + rest

        frames = []
        for snapshot in (self.transition.before, self.transition.after):
            said = {translated(a.slot): translated(a.holds) for a in snapshot.aspects if a.holds is not None}
            frames.append({slot: holds for slot, holds in said.items() if slot and holds})
        return frames[0], frames[1]


def ways(knowledge: KnowledgeBase) -> list[Way]:
    """Everything that can be done, what is known first."""
    found = [
        Way(
            name=action.__name__,
            kinds={role: kind.__name__ for role, kind in role_kinds(action).items()},
            transition=action.transition(),
        )
        for action in knowledge.actions
        if not action.is_general
    ]
    written, known = knowledge.describer.written_actions, {way.name for way in found}
    for name in sorted(set(written) - known):
        whole, above = written[name], written[name].parent
        while above in written:
            whole, above = whole.completed_by(written[above]), written[above].parent
        if whole.steps:
            kinds = {role.name: role.kind for role in whole.roles if not role.part_of}
            found.append(Way(name=name, kinds=kinds, transition=whole.transition))
    return found


@dataclass(frozen=True, kw_only=True)
class Remedy:
    way: Way
    bound: dict[str, str]

    @property
    def repair(self) -> RepairBy:
        others = {role: player for role, player in self.bound.items() if role not in (TARGET, ROBOT)}
        return RepairBy(
            action=self.way.name,
            target=self.bound[TARGET],
            others=tuple(Argument(name=role, value=player) for role, player in others.items()),
        )


def remedies(
    knowledge: KnowledgeBase, condition: str, kinds: dict[str, str], among: list[Way] | None = None
) -> list[Remedy]:
    """
    The actions that make a condition true, each with who plays its roles.

    :param kinds: the things that the condition is about, with their classes.
    :param among: what can be done, if that was looked up already.
    """
    if not (found := requirement(condition)):
        return []
    slot, held = found
    candidates = (Remedy(way=way, bound=bound) for way in among or ways(knowledge) if (bound := way.binding(slot, held)))
    return [remedy for remedy in candidates if _all_fit(knowledge, remedy, kinds)]


def _all_fit(knowledge: KnowledgeBase, remedy: Remedy, kinds: dict[str, str]) -> bool:
    """Whether everybody can play the role.  What is only known in general may still be the right thing."""
    for role, player in remedy.bound.items():
        wanted = remedy.way.kinds.get(role)
        given = kinds.get(player) if "." not in player else WHERE_THINGS_ARE
        if wanted and given and not (knowledge.is_a_on_file(given, wanted) or knowledge.is_a_on_file(wanted, given)):
            return False
    return True


def consequences(among: list[Way], slot: str, becomes: str) -> dict[str, tuple[str | None, str]]:
    """
    What else is different for the robot whenever a slot of a thing changes like that, with what it was before: once a thing is no longer
    held, the hand is empty.  It is whatever all actions agree on that change such a slot.
    """
    name, found = slot.partition(".")[2], None
    for way in among:
        changes = way.transition.changes
        if any(e.slot.partition(".")[2] == name and e.becomes == becomes for e in changes):
            too = {e.slot: (e.was, e.becomes) for e in changes if e.slot.startswith(f"{ROBOT}.")}
            found = too if found is None else {s: v for s, v in found.items() if too.get(s) == v}
    return {s: v for s, v in (found or {}).items() if s != slot}


def at_odds(knowledge: KnowledgeBase, conditions: typing.Iterable[str], kinds: dict[str, str]) -> list[str]:
    """
    Which conditions cannot be true at the same time, as sentences that say what contradicts what.  That a hand holds one thing only is
    said nowhere: picking up needs an empty hand, and whatever is held leaves none, so two things cannot be picked up one after the other.
    """
    problems, held, made, among = [], {}, [], ways(knowledge)
    for condition in dict.fromkeys(conditions):
        if not (found := requirement(condition)):
            continue
        slot, value = found
        if held.setdefault(slot, value) != value:
            problems.append(
                f"You gave both {slot} == {held[slot]} and {condition}, but it can only be one of them at a time. Keep the one that "
                f"holds when the action itself begins."
            )
        needs = {}
        if options := remedies(knowledge, condition, kinds, among):
            needs, _ = options[0].way.seen_by(options[0].bound)
            needs.pop(slot, None)  # that it is not so yet is no need, but the reason to do it
        lasting = {other: becomes for other, (_, becomes) in consequences(among, slot, value).items()}
        made.append((condition, slot, needs, lasting))
    for (one, _, needs, lasting), (other, _, needs_too, lasting_too) in itertools.combinations(made, 2):
        if (slot := _clash(lasting, needs_too)) and _clash(lasting_too, needs):
            problems.append(
                f"You gave both {one} and {other}. As long as one of them is true, {slot} is {lasting[slot]}, and the other can only be "
                f"made true while it is {needs_too[slot]}. Keep the one that the action cannot do without."
            )
    for (one, own, _, lasting), (slot, value) in itertools.product(made, held.items()):
        if slot != own and {lasting.get(slot), value} == {"True", "False"}:
            problems.append(f"You gave both {one} and {slot} == {value}, but {slot} is {lasting[slot]} whenever {one}. Keep one.")
    return problems


def _clash(lasting: dict[str, str], needs: dict[str, str]) -> str | None:
    """A slot that stays the other way than it is needed."""
    return next((s for s in lasting if s in needs and {lasting[s], needs[s]} == {"True", "False"}), None)
