"""
A new action in short questions instead of one long one.  Each has a small form of its own, whose choices are read from the frames of the
things that take part, and is asked only once the answers before it have been checked.  What can be worked out is not asked: which action
repairs a condition follows from the frames before and after of the known ones, and what a condition may say follows from what changes.
"""

from __future__ import annotations

import abc
import collections
import dataclasses
import functools
import json
import re
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.elsewhere import without_what_is_elsewhere
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expressions import requirement
from kr_systems.knowledge_systems.frames.frame_classes.generated import (
    ActionDescription,
    Argument,
    GeneratedExpectation,
    Goal,
    NewSlot,
    Parameter,
    RepairBy,
    Role,
    DescribedStep,
)
from kr_systems.knowledge_systems.frames.frame_classes.movements import MOVEMENTS, OF_THE_HAND, PLACES, Movement
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.frame_classes.records import violations
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Aspect
from kr_systems.knowledge_systems.frames.frame_classes.units import KEPT_IN, OF_MOVING, kept_in
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase, Origin
from kr_systems.knowledge_systems.frames.knowledge.checks import TARGET, check_action_so_far, check_actions, role_kinds, roles_of_step
from kr_systems.knowledge_systems.frames.knowledge.known_parts import may_have
from kr_systems.knowledge_systems.frames.knowledge.mending import PLACE, ROBOT, Way, at_odds, consequences, remedies, ways
from kr_systems.knowledge_systems.frames.language.contracts import Contract, record
from kr_systems.knowledge_systems.frames.writing.questions import in_order
from kr_systems.knowledge_systems.frames.writing.short_questions import CHANCE, WHY

YES_NO = {"type": "boolean"}
HELD, PRESENT = ".held", ".present"
USUAL = 0.8
"""In how many cases a fact has to be true to be worth keeping, so that it does not come and go with every guess."""
MOST_NAMED = 3
"""How many known actions are named to show what a role is."""
EXAMPLES = 2
"""How many known actions are shown with each question, in the very form that its answer has to have."""


@dataclass(frozen=True, kw_only=True)
class ActionSoFar:
    """An action of which some questions are answered already."""

    knowledge: KnowledgeBase
    name: str | None
    """What it is called, or None if any action will do that reaches the goal."""
    goal: Goal | None
    instruction: str | None
    told: ActionDescription

    @classmethod
    def begin(
        cls, knowledge: KnowledgeBase, name: str | None, goal: Goal | None, instruction: str | None
    ) -> ActionSoFar:
        nothing = ActionDescription(
            name=name or "", summary="", roles=(), parameters=(), new_slots=(), expectations=(), steps=(), before=(),
            after=(), origin=Origin.MODEL.value,
        )  # fmt: skip
        return cls(knowledge=knowledge, name=name, goal=goal, instruction=instruction, told=nothing)

    def but(self, told: ActionDescription) -> ActionSoFar:
        return dataclasses.replace(self, told=told)

    @property
    def kinds(self) -> dict[str, str]:
        """Who takes part, with their classes."""
        return {ROBOT: "Robot"} | {role.name: role.kind for role in self.told.roles}

    @functools.cached_property
    def vocabulary(self) -> tuple[NewSlot, ...]:
        """Every property that has a name already although no class has it yet, because some action or event is about it."""
        written = (slot for action in self.knowledge.describer.written_actions.values() for slot in action.new_slots)
        named = {(slot.kind, slot.name): slot for slot in (*self.knowledge.slots_to_come(), *written)}
        return tuple(slot for slot in named.values() if self.knowledge.knows(slot.kind) and slot.yes_or_no)

    @functools.cached_property
    def properties(self) -> dict[str, NewSlot | None]:
        """What can be true or false of those who take part, such as target.held, with the slot if no class has it yet."""
        found: dict[str, NewSlot | None] = {}
        new = {slot.name: slot for slot in self.told.new_slots}
        for role, name in self.kinds.items():
            kind = self.knowledge.kind(name)
            own = [s for s in self.knowledge.slots(kind).values() if not s.is_background and not s.is_part]
            truths = [s.name for s in own if self.knowledge.value_type(kind, s.name) is bool and s.name not in kind.shares]
            found |= {f"{role}.{slot}": None for slot in truths}
            for slot in (*self.vocabulary, *new.values()):
                if self.knowledge.is_kind_of(name, slot.kind):
                    found.setdefault(f"{role}.{slot.name}", slot)
        return found

    @functools.cached_property
    def known_actions(self) -> list[ActionDescription]:
        """Those on file and those that were learned, except this one."""
        learned = [self.knowledge.action(name).described_by for name in self.knowledge.learned_actions]
        known = {action.name: action for action in (*self.knowledge.describer.written_actions.values(), *learned)}
        return [known[name] for name in sorted(known) if name != self.told.name]

    @functools.cached_property
    def players(self) -> dict[str, Role]:
        """
        Every part besides the target that somebody plays in a known action, the usual ones first.  A new action has the same ones, so
        that whatever is used is a tool in all of them, and is not called by a new name each time.
        """
        counted = collections.Counter()
        words: dict[str, dict[str, None]] = {}
        roles: dict[str, Role] = {}
        for role in (role for action in self.known_actions for role in action.roles):
            if role.name not in TARGET and not role.part_of and self.knowledge.knows(role.kind):
                key = f"{role.name}: {role.kind}"
                counted[key] += 1
                roles.setdefault(key, role)
                words.setdefault(key, {}).update(dict.fromkeys(filter(None, role.prepositions)))
        usual = sorted(counted, key=lambda key: (-counted[key], key))
        return {
            key: Role(name=roles[key].name, kind=roles[key].kind, prepositions=tuple(words[key])) for key in usual
        }

    @functools.cached_property
    def main(self) -> Aspect | None:
        """What the action is done for."""
        return self.told.after[0] if self.told.after else None

    @functools.cached_property
    def released(self) -> str | None:
        """Who is in the hand at first and not any more afterwards."""
        return next((a.slot.partition(".")[0] for a in self.told.after if a.slot.endswith(HELD) and a.holds == "False"), None)

    def place_of(self, role: str) -> str | None:
        """The expression for where somebody is, or for the role itself if it is a place."""
        return next((place for place in (role, f"{role}.{PLACE}") if place in self.places), None)

    @functools.cached_property
    def independent(self) -> list[str]:
        """Every property, except those of the robot that follow from what becomes of the things."""
        follow = {
            other
            for slot in self.properties
            for becomes in ("True", "False")
            for other in consequences(self.ways, slot, becomes)
        }
        return [slot for slot in self.properties if slot not in follow]

    @functools.cached_property
    def places(self) -> dict[str, str]:
        """Where something can be, such as target.location, or the name of a role that is a place itself."""
        found = {}
        for role, name in self.kinds.items():
            kind = self.knowledge.kind(name)
            if issubclass(kind, Surface):
                found[role] = f"at or on the {role}"
            elif self.has_a_place(role) and role != ROBOT:
                found[f"{role}.{PLACE}"] = f"where the {role} is"
        return found

    def has_a_place(self, role: str) -> bool:
        kind = self.knowledge.kind(self.kinds[role])
        return PLACE in self.knowledge.slots(kind) and PLACE not in kind.shares

    @functools.cached_property
    def ways(self) -> list[Way]:
        """Everything that can be done, apart from this action itself."""
        return [way for way in ways(self.knowledge) if way.name != self.told.name]

    @property
    def located(self) -> list[str]:
        """The slots that say where somebody or something is."""
        return [f"{role}.{PLACE}" for role in self.kinds if self.has_a_place(role)]

    def in_words(self) -> str:
        """What was answered so far."""
        told = self.told
        if not told.roles:
            return ""
        who = "; ".join(
            f"{r.name}: a {r.kind}" + (f", a part of the {r.part_of}" if r.part_of else "") for r in told.roles
        )
        lines = [f"{told.name}: {told.summary}", f"Takes part: {who}; {ROBOT}: the robot itself"]
        before = {aspect.slot: aspect.holds for aspect in told.before}
        changed = [f"{a.slot}: {before.get(a.slot) or 'anything'} becomes {a.holds}" for a in told.after]
        lines.append(f"Changes: {'; '.join(changed)}" if changed else "")
        needed = [
            x.condition + (f" (else {x.otherwise})" if x.otherwise else "") for x in told.expectations
        ]
        lines.append(f"Has to be true first: {'; '.join(needed)}" if needed else "")
        lines += [f"Step: {step}" for step in told.steps]
        return "\n".join(filter(None, lines))

    @functools.cached_property
    def like_it(self) -> list[ActionDescription]:
        """
        Known actions with the same sort of parts, the most alike first: those whose roles are introduced by the same words, and have
        classes that go together.
        """
        words = set((self.instruction or "").lower().split())
        known = [action for action in self.known_actions if not action.parent and action.steps]

        def difference(action: ActionDescription) -> tuple:
            said = {word for role in action.roles for word in role.prepositions if word}
            theirs, ours = [role.kind for role in action.roles], [role.kind for role in self.told.roles]
            missing = sum(kind not in theirs for kind in ours) + sum(kind not in ours for kind in theirs)
            return (missing if ours else 0, -len(said & words), len(said - words), action.name)

        return sorted(known, key=difference)


class ActionStep(Contract[ActionSoFar, ActionDescription]):
    """One of the questions.  Its answer is the description with what was added to it."""

    task = "Describe one side of an action that has no frame yet. The robot works out by itself how it moves."
    is_needed: typing.ClassVar[bool] = True
    """Whether an action is of no use without an answer.  What is merely good to know is left out if nobody can tell."""

    def subject(self, question: ActionSoFar) -> str:
        return question.name or str(question.goal)

    def applies(self, question: ActionSoFar) -> bool:
        """Whether there is anything to ask."""
        return True

    @abc.abstractmethod
    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        """What the answer would have been for an action that is known, to show the form by an example."""

    @abc.abstractmethod
    def choices(self, question: ActionSoFar) -> dict[str, str]:
        """What there is to choose from, by section."""

    def background(self, question: ActionSoFar) -> dict[str, str]:
        return {
            **self.choices(question),
            "examples": self.examples(question),
            "instruction": question.instruction or "",
            "so_far": question.in_words(),
        }

    def examples(self, question: ActionSoFar) -> str:
        """Known actions in the form of the answer, so that there is no doubt what it looks like."""
        shown = []
        for action in question.like_it:
            known = dataclasses.replace(question, name=action.name, goal=None, instruction=None, told=action)
            if any(not question.knowledge.knows(role.kind) for role in action.roles) or not self.applies(known):
                continue
            answer = self.as_answer(known)
            if any(answer.values()) and not violations(self.schema(known), answer):
                shown.append(f"{action.name}: {action.summary}\n{json.dumps(answer, ensure_ascii=False)}")
            if len(shown) == EXAMPLES:
                break
        return "\n\n".join(shown)

    def check(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        return check_action_so_far(question.knowledge, answer, question.name)


def one_of(names: typing.Iterable[str], **more: typing.Any) -> dict[str, typing.Any]:
    return {"type": "string", "enum": list(dict.fromkeys(names)), **more}


def listed(lines: typing.Mapping[str, str]) -> str:
    return "\n".join(f"- {name}: {text}" if text else f"- {name}" for name, text in lines.items())


# Who takes part ------------------------------------------------------------------------------------------


class WhoContract(ActionStep):
    may_be_outside = True
    more_voices = 2
    is_separable = True
    rules = (
        "Describe the action in general, not for this one instruction. It is stored and used again.",
        "The target is what the action is done to. In the instruction it comes right after the verb, without a word such as "
        "with or into before it. Everything else that it cannot do without has a role of its own: "
        "the tool, what is put on or into something, where it goes, and the place where it is done.",
        "Each of the others is one of the known roles, whatever the thing itself is called. No role is taken twice.",
        "Look at the instruction: whatever comes after a word such as with, into, onto or from has a role, and that word "
        "belongs to it. No two roles have the same word.",
        "For the target take the most general class to which this can be done, and no class that only fits this instruction.",
        "What fills a vessel is a Substance and not the vessel. If both matter, both have a role.",
        "Name a part only if the action is done to a part and not to the whole.",
        "The robot takes part anyway. Leave it out.",
    )

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        kinds = [*self._kinds(question), *self._part_kinds(question)]
        roles = {key: self._how_it_is_used(question, role) for key, role in question.players.items()}
        return {
            "known_classes": "\n".join(f"- {k.__name__} ({k.__base__.__name__}): {k.description()}" for k in kinds),
            "known_roles": listed(roles),
        }

    def request(self, question: ActionSoFar) -> str:
        if question.name:
            wanted = f"What is {question.name}, and who or what takes part in it?"
        else:
            wanted = "Which action does this, and who or what takes part in it?"
        if goal := question.goal:
            wanted += f" It makes this true of its target, a {goal.kind}: {goal.slot} == {goal.value}."
        elif question.instruction:
            wanted += (
                f" In '{question.instruction}', the target is whatever is named right after the verb, whoever or whatever "
                f"it is. Everything else that is used, moved or given is among the others."
            )
        return wanted

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        kinds = [kind.__name__ for kind in self._kinds(question)]
        parts = [kind.__name__ for kind in self._part_kinds(question)]
        name = {"type": "string", "description": "snake_case, what the part is called."}
        words = {"type": "array", "items": {"type": "string"}, "description": "The words that introduce it."}
        named = {"name": {"type": "string", "description": "CamelCase gerund of the verb."}} if not question.name else {}
        part = record(name=name, kind=one_of(parts), of={"type": "string", "description": "The role that it is a part of."})
        return record(
            **named,
            summary={"type": "string", "description": "What is done, in a sentence."},
            target=one_of(kinds, description="The class of what it is done to."),
            others={"type": "array", "items": record(role=one_of(question.players), words=words)},
            **({"parts": {"type": "array", "items": part, "description": "Usually none."}} if parts else {}),
        )

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        roles = question.told.roles
        return {
            "summary": question.told.summary,
            "target": next(role.kind for role in roles if role.name == TARGET[0]),
            "others": [
                {"role": f"{role.name}: {role.kind}", "words": list(role.prepositions)}
                for role in roles
                if role.name != TARGET[0] and not role.part_of
            ],
            "parts": [{"name": role.name, "kind": role.kind, "of": role.part_of} for role in roles if role.part_of],
        }

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        roles = [Role(name=TARGET[0], kind=data["target"], prepositions=("",))]
        for other in data["others"]:
            words = tuple(dict.fromkeys(word.strip().lower() for word in other["words"] if word.strip()))
            role = question.players[other["role"]]
            roles.append(dataclasses.replace(role, prepositions=words))
        usual = list(question.players)
        roles[1:] = sorted(roles[1:], key=lambda role: usual.index(f"{role.name}: {role.kind}"))
        for part in data.get("parts", ()):
            if not may_have(question.knowledge, data["target"], part["kind"]):
                continue  # nothing of that sort is known to have one, so it was only another word for the thing
            roles.append(Role(name=part["name"], kind=part["kind"], prepositions=(), part_of=part["of"]))
        name = question.name or data["name"]
        return dataclasses.replace(question.told, name=name, summary=data["summary"], roles=tuple(roles))

    def check(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        problems, goal = super().check(question, answer), question.goal
        if goal and not question.knowledge.is_kind_of(goal.kind, answer.roles[0].kind):
            problems.append(f"The target has to be a {goal.kind}, or something more general.")
        return problems

    def _how_it_is_used(self, question: ActionSoFar, role: Role) -> str:
        """The words that introduce a role, and what plays it in known actions."""
        has = [a.name for a in question.known_actions if any((r.name, r.kind) == (role.name, role.kind) for r in a.roles)]
        words = f"after the word {' or '.join(role.prepositions)}, " if role.prepositions else ""
        return f"{words}as in {', '.join(has[:MOST_NAMED])}"

    def _kinds(self, question: ActionSoFar) -> list[type[Entity]]:
        knowledge = question.knowledge
        settled = [k for k in knowledge.kinds if not knowledge.is_provisional(k.__name__) and k.__name__ != "Robot"]
        return in_order(knowledge, [k for k in settled if not issubclass(k, Part)])

    def _part_kinds(self, question: ActionSoFar) -> list[type[Entity]]:
        return in_order(question.knowledge, [k for k in question.knowledge.kinds if issubclass(k, Part) and k is not Part])


# What it changes ------------------------------------------------------------------------------------------


class ChangesContract(ActionStep):
    """
    What it is done for is always named after what is done, so that it is not called one thing today and another tomorrow.  What it has in
    common with other actions is said besides, in their words.
    """

    is_separable = True
    rules = (
        "Under done, put the action itself: the past participle of its verb, as one says it of the target afterwards.",
        "Under same_as, choose the known property of the target that is reached by just this, so that whoever asks for it could ask for this "
        "action instead. Null if it is only a consequence, or merely similar.",
        "Under released, name what is brought along in the hand in order to be left there, and where that is. Null if the hand keeps what "
        "it has, or holds nothing. A tool stays in the hand, and what the action takes off or out was never brought along. "
        "If something is only emptied or cleaned there, it is not left there either.",
        "The action itself begins once everything has been found, fetched and picked up, so none of that is a change.",
    )

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        return {
            "known_properties": ", ".join(self._properties(question)),
            "known_places": listed(question.places),
        }

    def request(self, question: ActionSoFar) -> str:
        wanted = f"What is different once {question.told.name} is done?"
        if goal := question.goal:
            wanted += f" At least {TARGET[0]}.{goal.slot} is {goal.value} then, and was not before."
        return wanted

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        form: dict[str, typing.Any] = {}
        if not question.goal:
            form["done"] = {"type": "string", "description": "snake_case, the past participle."}
            form["passes"] = {**YES_NO, "description": "True if it is only so for a while."}
        if properties := self._properties(question):
            form["same_as"] = {"anyOf": [one_of(properties), {"type": "null"}]}
        if (movable := self._movable(question)) and question.places:
            left = record(what=one_of(movable), where=one_of(question.places))
            form["released"] = {"anyOf": [left, {"type": "null"}]}
        return record(**form)

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        told, main = question.told, question.main
        if not main or main.holds != "True" or not _is_named_after(told.name, main.slot.partition(".")[2]):
            return {}  # it is no example of what is asked for here
        after = {aspect.slot: aspect.holds for aspect in told.after}
        slots = {slot.name: slot for slot in question.vocabulary}
        name, left = main.slot.partition(".")[2], question.released
        where = after.get(f"{left}.{PLACE}")
        properties = self._properties(question)
        answer = {
            "done": name,
            "passes": name in slots and slots[name].transient,
            "same_as": next((x for s, h in after.items() if (x := f"{s} == {h}") in properties and s != main.slot), None),
            "released": {"what": left, "where": where} if left and where else None,
        }
        return {name: said for name, said in answer.items() if name in self.schema(question)["properties"]}

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        before: dict[str, str | None] = {}
        after: dict[str, str] = {}
        if goal := question.goal:
            main = f"{TARGET[0]}.{goal.slot}"
            after[main] = str(goal.value)
            before[main] = {"True": "False", "False": "True"}.get(after[main])
        else:
            main = f"{TARGET[0]}.{data['done']}"
            before[main], after[main] = "False", "True"
        if data.get("same_as"):
            slot, holds = requirement(data["same_as"])
            before.setdefault(slot, None)
            after.setdefault(slot, holds)
        left = data.get("released")
        if left and left["where"].partition(".")[0] != left["what"]:  # to be left where it is itself is not to be left at all
            slot, at = left["what"] + HELD, f"{left['what']}.{PLACE}"
            before |= {slot: "True", at: None}
            after |= {slot: "False", at: left["where"]}
        for slot in list(after):
            for other, (was, becomes) in consequences(question.ways, slot, after[slot]).items():
                before.setdefault(other, was)
                after.setdefault(other, becomes)
        new = {}
        for path in after:
            role, _, name = path.partition(".")
            if slot := question.properties.get(path):
                new[(slot.kind, name)] = slot
            elif path == main and not goal and path not in question.properties:
                kind = question.kinds[role]
                new[(kind, name)] = NewSlot(kind=kind, name=name, yes_or_no=True, transient=data["passes"])
        return dataclasses.replace(
            question.told, new_slots=tuple(new.values()), before=Aspect.all(before), after=Aspect.all(after)
        )

    def check(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        name = answer.after[0].slot.partition(".")[2]
        if not question.goal and not _is_named_after(question.told.name, name):
            return [f"{name} is not the past participle of the verb in {question.told.name}. Under done, give that."]
        return check_action_so_far(question.knowledge, answer, question.name, question.goal)

    def _properties(self, question: ActionSoFar) -> list[str]:
        """What some known action makes of such a thing.  Where things are is asked for by itself."""
        made = {(e.slot.partition(".")[2], e.becomes) for way in question.ways for e in way.transition.changes}
        return [
            f"{path} == {holds}"
            for path in question.independent
            for holds in ("True", "False")
            if (path.partition(".")[2], holds) in made
            and path.startswith(f"{TARGET[0]}.")
            and not path.endswith((HELD, PRESENT))
        ]

    def _movable(self, question: ActionSoFar) -> list[str]:
        return [role for role in question.kinds if role + HELD in question.properties]


def _is_named_after(action: str, participle: str) -> bool:
    """Whether a word can be the past participle of the verb that an action is called by.  Even irregular ones begin alike."""
    return participle[:1] == action[:1].lower()


# What has to be true first ---------------------------------------------------------------------------------


def conditions(question: ActionSoFar) -> dict[str, str]:
    """
    Everything that could be asked for beforehand about those who take part, with who can see to it.  What this action brings about, or
    what it needs to be false before, is not among it.
    """
    before = {aspect.slot: aspect.holds for aspect in question.told.before}
    after = {aspect.slot: aspect.holds for aspect in question.told.after}
    candidates = [f"{slot} == {where}" for slot in question.located for where in question.places if slot != where]
    candidates += [f"{slot} == {holds}" for slot in question.properties for holds in (True, False)]
    found = {}
    for condition in candidates:
        slot, holds = requirement(condition)
        if after.get(slot) == holds or before.get(slot) not in (None, holds):
            continue  # it would be done already, or go against what was said about the frame before
        possible = seen_to_by(question, condition)
        is_open = slot in question.independent and not question.properties[slot]
        if not possible and (slot in after or not is_open):
            continue  # it is what makes the action worth while, or no class has such a slot, and nobody can see to it
        found[condition] = f"else {possible[0].action}" if possible else ""
    return found


def seen_to_by(question: ActionSoFar, condition: str) -> list[RepairBy]:
    """
    What makes a condition true.  If one of the basic actions does, it is that, and nothing has to be asked.
    """
    written = question.knowledge.describer.written_actions
    found = [remedy.repair for remedy in remedies(question.knowledge, condition, question.kinds, question.ways)]
    basic = [way for way in found if way.action not in written and way.action not in question.knowledge.learned_actions]
    return basic[:1] or found


class NeedsContract(ActionStep):
    """
    Three things are asked for: what is in the hand, where it is done, and what else has to be so.  The conditions follow from that,
    always in the same order, which is the one that people see to them in.
    """

    is_separable = True
    rules = (
        "Under hand, name what the robot works with: the tool, or else the thing itself if it has to be held. Null if the hand "
        "only has to be free.",
        "Under where, name the one at whose place it is done. Something that is in the hand goes along, so it is never that. Null if "
        "that is simply where the target is, or if it can be done anywhere.",
        "Under also, choose a condition only if hardly anybody would begin without it, since it makes no sense then or goes wrong. That "
        "everything is there is seen to anyway. Usually there is nothing else.",
    )

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        return {"known_conditions": listed({c: f"({by})" if by else "" for c, by in self._others(question).items()})}

    def request(self, question: ActionSoFar) -> str:
        return f"What has to be true before {question.told.name} can be done?"

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        form: dict[str, typing.Any] = {}
        if not question.released:  # else it is in the hand, and is taken to where it is left
            hands, places = self._hands(question), self._places(question)
            if hands:
                form["hand"] = {"anyOf": [one_of(hands), {"type": "null"}]}
            if places:
                form["where"] = {"anyOf": [one_of(places), {"type": "null"}]}
        if others := self._others(question):
            form["also"] = {"type": "array", "items": one_of(others)}
        return record(**form)

    def applies(self, question: ActionSoFar) -> bool:
        return True

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        needed = [x.condition for x in question.told.expectations]
        others = self._others(question)
        answer = {
            "hand": next((role for role in self._hands(question) if f"{role}{HELD} == True" in needed), None),
            "where": next((r for r, at in self._places(question).items() if f"{ROBOT}.{PLACE} == {at}" in needed), None),
            "also": [condition for condition in needed if condition in others],
        }
        return {name: said for name, said in answer.items() if name in self.schema(question)["properties"]}

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        hand, where = data.get("hand"), question.place_of(data["where"]) if data.get("where") else None
        after = {aspect.slot: aspect.holds for aspect in question.told.after}
        if left := question.released:
            hand, where = left, after.get(f"{left}.{PLACE}")
        if hand and where == f"{hand}.{PLACE}":
            where = None  # it goes along
        if not where:  # whatever is not in the hand has to be where the robot is, and the target above all
            others = (role for role in question.kinds if role not in (hand, ROBOT) and not self._is_part(question, role))
            where = next((place for role in others if (place := question.place_of(role))), None)
        needed = [f"{role}{PRESENT} == True" for role in question.kinds if role != hand and not self._is_part(question, role)]
        needed += sorted(condition for condition in data.get("also", ()) if not hand or not condition.startswith(f"{hand}.{PLACE} "))
        needed.append(f"{hand}{HELD} == True" if hand else f"{ROBOT}.hand_empty == True")
        needed.append(f"{ROBOT}.{PLACE} == {where}")
        possible = conditions(question)
        expected = []
        for condition in dict.fromkeys(needed):
            if condition in possible:
                ways = seen_to_by(question, condition)
                repair = ways[0] if len(ways) == 1 else None
                expected.append(
                    GeneratedExpectation(condition=condition, sentence=in_a_sentence(condition), otherwise=repair)
                )
        # a property that no class has yet becomes a slot as soon as something depends on it
        named = (question.properties.get(requirement(x.condition)[0]) for x in expected)
        slots = tuple(dict.fromkeys((*question.told.new_slots, *(slot for slot in named if slot))))
        return dataclasses.replace(question.told, expectations=tuple(expected), new_slots=slots)

    def check(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        problems = at_odds(question.knowledge, [x.condition for x in answer.expectations], question.kinds)
        return problems or super().check(question, answer)

    def _hands(self, question: ActionSoFar) -> list[str]:
        possible = conditions(question)
        return [role for role in question.kinds if f"{role}{HELD} == True" in possible and not self._is_part(question, role)]

    def _places(self, question: ActionSoFar) -> dict[str, str]:
        found = {role: question.place_of(role) for role in question.kinds if not self._is_part(question, role)}
        return {role: place for role, place in found.items() if place}

    def _others(self, question: ActionSoFar) -> dict[str, str]:
        """What nobody can tell from who takes part: in which state they are, and what is kept where."""
        follows = (HELD, PRESENT)
        return {
            condition: by
            for condition, by in conditions(question).items()
            if by
            and not (slot := requirement(condition)[0]).startswith(f"{ROBOT}.")
            and not slot.endswith(follows)
            and not (slot.endswith(f".{PLACE}") and requirement(condition)[1] not in question.kinds)  # only on or in a place
        }

    def _is_part(self, question: ActionSoFar, role: str) -> bool:
        return any(r.name == role and r.part_of for r in question.told.roles)


def in_a_sentence(condition: str) -> str:
    """A condition in words, always in the same ones."""
    slot, holds = requirement(condition)
    role, _, name = slot.partition(".")
    who, is_so = f"the {role}".replace("_", " "), "is" if holds != "False" else "is not"
    if slot == f"{ROBOT}.hand_empty":
        return f"the hand {is_so} free"
    if name == PLACE:
        other, _, theirs = holds.partition(".")
        return f"{who} is where the {other} is" if theirs else f"{who} is at the {other}"
    said = {HELD: "in the hand", PRESENT: "where it is believed to be"}.get(f".{name}", name.replace("_", " "))
    return f"{who} {is_so} {said}"


class RepairsContract(ActionStep):
    """Only for conditions that several actions make true, or none that is known."""

    is_needed = False
    rules = (
        "Take the action that people would do for just this, and nothing that does more than that.",
        "Null if nobody would do anything about it.",
    )

    def applies(self, question: ActionSoFar) -> bool:
        return bool(self._open(question))

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        return {"known_conditions": listed({key: x.condition for key, (x, _) in self._open(question).items()})}

    def request(self, question: ActionSoFar) -> str:
        return f"If one of these conditions is not true, what is done about it before {question.told.name}?"

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        form = {}
        for key, (_, options) in self._open(question).items():
            named = {"type": "string", "description": "CamelCase gerund of the verb."}
            form[key] = {"anyOf": [one_of(way.action for way in options) if options else named, {"type": "null"}]}
        return record(**form)

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        return {key: x.otherwise and x.otherwise.action for key, (x, _) in self._open(question).items()}

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        repairs = {}
        for key, (expected, options) in self._open(question).items():
            if data[key]:
                by_name = {way.action: way for way in options}
                owner = requirement(expected.condition)[0].partition(".")[0]
                repairs[expected.condition] = by_name.get(data[key], RepairBy(action=data[key], target=owner))
        expectations = [
            dataclasses.replace(x, otherwise=x.otherwise or repairs.get(x.condition)) for x in question.told.expectations
        ]
        return dataclasses.replace(question.told, expectations=tuple(expectations))

    def _open(self, question: ActionSoFar) -> dict[str, tuple[GeneratedExpectation, list[RepairBy]]]:
        found = {}
        for expected in question.told.expectations:
            options = seen_to_by(question, expected.condition) if requirement(expected.condition) else []
            if len(options) != 1:
                found[re.sub(r"\W+", "_", expected.condition)[:60]] = (expected, options)
        return found


PLACES_OF_STEPS = ("before", "main", "after")


# How it is done --------------------------------------------------------------------------------------------


class StepsContract(ActionStep):
    """
    The one step that does the work, and what comes right before and after it if anything does.  So two answers can be compared place by
    place, and a step that is only mentioned now and then does not make another action of it.
    """

    beside = ("repeats",)
    more_voices = 2
    is_separable = True
    rules = (
        "Under main, give the one step that brings about what the action is done for. Usually it is the only one.",
        "Under before and after, give a step only if the action goes wrong without it, or else null.",
        "What has to be true first is seen to already, so no step fetches, finds or goes to anything.",
        "The hand holds already what it needs, and lets go by itself of what stays somewhere, so that is no step either.",
        "Take a known action if one does just that, and otherwise the closest movement. Say who plays its roles: target is what is moved, "
        "and the others say with what, or where to. Leave out a role if none of those who take part plays it. Nobody plays two roles.",
        "A known action has only the roles in brackets. If one of those who take part has no place among them, take a movement.",
        "The words are a short phrase for people, without numbers.",
    )

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        movements = {name: kind.description() for name, kind in MOVEMENTS.items() if kind is not Movement}
        actions = [
            f"{name}({', '.join(sorted(set(roles_of_step(question.knowledge, name) or ()) - {ROBOT}))})"
            for name in self._actions(question)
        ]
        return {
            "known_movements": f"{listed(movements)}\nEach has the roles {', '.join((*TARGET, *PLACES))}. Give those that matter.",
            "known_actions": ", ".join(actions),
        }

    def request(self, question: ActionSoFar) -> str:
        return f"What does {question.told.name} usually consist of?"

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        actions = self._actions(question)
        roles = {role for name in actions for role in roles_of_step(question.knowledge, name) or ()} - {ROBOT}
        players = [role for role in question.kinds if role != ROBOT]

        def form(names: list[str], of_these: typing.Iterable[str]) -> dict[str, typing.Any]:
            """A step that is one of these, with roles that such a thing has."""
            value = one_of(players, description="One of those who take part.")
            return record(
                action=one_of(names),
                roles={"type": "array", "items": record(name=one_of(of_these), value=value)},
                repeats={**YES_NO, "description": "Whether it is done over and over."},
                words={"type": "string"},
            )

        movements = _movements()
        either = [form(movements, (*TARGET, *PLACES)), form(actions, sorted(roles))]
        return record(before={"anyOf": [*either, {"type": "null"}]}, main={"anyOf": either}, after={"anyOf": [*either, {"type": "null"}]})

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        steps = [step for step in question.told.steps if step.action not in OF_THE_HAND]
        if not 0 < len(steps) <= len(PLACES_OF_STEPS):
            return {}
        said = [
            {
                "action": step.action,
                "roles": [{"name": r.name, "value": r.value} for r in step.roles if r.value in question.kinds],
                "repeats": step.repeats,
                "words": step.words,
            }
            for step in steps
        ]
        at = next((at for at, step in enumerate(steps) if step.until), len(steps) - 1)
        if at > 1 or len(steps) - at > 2:
            at = 1  # of three, it is the one in the middle
        return {
            "before": said[at - 1] if at else None,
            "main": said[at],
            "after": said[at + 1] if at + 1 < len(said) else None,
        }

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        steps = [
            DescribedStep(
                **{**step, "roles": tuple(Argument(**role) for role in step["roles"])},
                until=f"{question.main.slot} == {question.main.holds}" if place == "main" and question.main else None,
            )
            for place in PLACES_OF_STEPS
            if (step := data[place])
        ]
        return dataclasses.replace(question.told, steps=tuple(steps))

    def check(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        both = [
            f"{step.action} has {' and '.join(names)} played by the {value}. Nobody plays two roles in a step. Say who else it is, or "
            f"leave one out."
            for step in answer.steps
            for value in dict.fromkeys(role.value for role in step.roles)
            if len(names := [role.name for role in step.roles if role.value == value]) > 1
        ]
        return both + self._cannot_play(question, answer) + check_actions(question.knowledge, (answer,), question.name, question.goal)

    def _cannot_play(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        """Who is given a role of a known action that nothing of such a kind can have there."""
        knowledge, problems = question.knowledge, []
        for step in answer.steps:
            accepted = self._accepted(question, step.action)
            for role in step.roles:
                kind, wanted = question.kinds[role.value], accepted.get(role.name)
                if wanted and not knowledge.is_a_on_file(kind, wanted) and not knowledge.is_a_on_file(wanted, kind):
                    problems.append(
                        f"The {role.name} of {step.action} has to be a {wanted}, and the {role.value} is a {kind}. Take another action "
                        f"or a movement."
                    )
        return problems

    def _accepted(self, question: ActionSoFar, action: str) -> dict[str, str]:
        """What can play the roles of a known action, with those of the more general one."""
        found: dict[str, str] = {}
        known = {each.name: each for each in question.known_actions}
        while action in known:
            found = {role.name: role.kind for role in known[action].roles} | found
            action = known[action].parent
        if question.knowledge.knows_action(action or ""):
            found = {n: k.__name__ for n, k in role_kinds(question.knowledge.action(action)).items()} | found
        return found

    def _actions(self, question: ActionSoFar) -> list[str]:
        """What can be a step: whatever is known, except what is done beforehand anyway."""
        knowledge = question.knowledge
        known = [action.__name__ for action in in_order(knowledge, knowledge.actions)]
        before = {way.action for x in question.told.expectations for way in seen_to_by(question, x.condition)[:1]}
        names = dict.fromkeys((*known, *knowledge.describer.written_actions))
        return [name for name in names if name not in before and name != question.told.name]


def _movements() -> list[str]:
    return [name for name, kind in MOVEMENTS.items() if kind is not Movement and name not in OF_THE_HAND]


# What usually plays the roles ---------------------------------------------------------------------------------


class PlayersContract(ActionStep):
    is_needed = False
    is_separable = True
    beside = ("others",)
    rules = (
        "Name the usual thing by its everyday name in CamelCase, a known one or a new one, as specific as people would. "
        "Null if it depends on the case.",
        "Under others, choose what people really use as well. Leave it empty if everything of the kind will do.",
    )

    def applies(self, question: ActionSoFar) -> bool:
        return bool(self._open(question))

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        return {"known_things": listed({r.name: ", ".join(self._of_kind(question, r)) for r in self._open(question)})}

    def request(self, question: ActionSoFar) -> str:
        roles = " and ".join(f"the {role.name}, a {role.kind}" for role in self._open(question))
        return f"What do people usually take for {question.told.name} as {roles}?"

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        form = {}
        for role in self._open(question):
            usual = {"anyOf": [{"type": "string"}, {"type": "null"}]}
            known = self._of_kind(question, role)
            others = {"type": "array", "items": one_of(known) if known else {"type": "string"}}
            form[role.name] = record(usual=usual, confidence=CHANCE, others=others)
        return record(**form)

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        return {
            role.name: {
                "usual": role.typical,
                "confidence": role.confidence,
                "others": [name for name in role.fits if name != role.typical],
            }
            for role in self._open(question)
        }

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        roles = []
        for role in question.told.roles:
            if said := data.get(role.name):
                usual, others = said["usual"], tuple(said["others"])
                fits = tuple(dict.fromkeys((*([usual] if usual else []), *others))) if others else ()
                sure = float(said["confidence"]) if usual else 0.0
                role = dataclasses.replace(role, typical=usual, confidence=sure, fits=fits)
            roles.append(role)
        return dataclasses.replace(question.told, roles=tuple(roles))

    def _open(self, question: ActionSoFar) -> list[Role]:
        return [role for role in question.told.roles if role.name != TARGET[0] and not role.part_of]

    def _of_kind(self, question: ActionSoFar, role: Role) -> list[str]:
        knowledge = question.knowledge
        known = [kind.__name__ for kind in in_order(knowledge, knowledge.kinds)]
        names = dict.fromkeys((*known, *sorted(knowledge.describer.kind_names)))
        return [name for name in names if name != role.kind and knowledge.is_a_on_file(name, role.kind)]


# What people know besides -----------------------------------------------------------------------------------------


class BesidesContract(ActionStep):
    """What is asked for is what the known actions have, by the same names, so that it can be compared."""

    is_needed = False
    is_separable = True
    rules = (
        "Give a measure if people would name one, or null. Under least and most, give what nine out of ten are between.",
        "Of each fact, say in how many of 100 ordinary cases it is true of the action.",
    )

    def applies(self, question: ActionSoFar) -> bool:
        return bool(self._measures(question) or self._facts(question))

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        return {}

    def request(self, question: ActionSoFar) -> str:
        return f"What else do people know about {question.told.name}: how long does it take, how much is taken, what can go wrong?"

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        number, units = {"type": "number"}, self._units(question)
        measure = record(unit=one_of(units), typical=number, least=number, most=number, confidence=CHANCE)
        fact = record(confidence=CHANCE, because=WHY)
        return record(
            measures=record(**{name: _or_null(measure) for name in self._measures(question)}),
            facts=record(**{name: fact for name in self._facts(question)}),
        )

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        measures = {p.name: p for p in question.told.parameters if None not in (p.least, p.most)}
        facts = {t.name: t for t in question.told.traits if t.value is True}
        said = ("unit", "typical", "least", "most", "confidence")
        return {
            "measures": {
                name: {each: getattr(measures[name], each) for each in said} if name in measures else None
                for name in self._measures(question)
            },
            "facts": {
                name: {"confidence": facts[name].confidence, "because": facts[name].because}
                if name in facts
                else {"confidence": 0.0, "because": ""}
                for name in self._facts(question)
            },
        }

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        parameters = []
        for name, said in data["measures"].items():
            if said:
                unit, factor = kept_in(said["unit"])
                typical, least, most = (float(f"{said[end] * factor:.12g}") for end in ("typical", "least", "most"))
                parameters.append(
                    Parameter(
                        name=name, unit=unit, typical=typical, least=least, most=most, confidence=float(said["confidence"]),
                    )
                )  # fmt: skip
        facts = (Trait(name=name, value=True, **said) for name, said in data["facts"].items() if said["confidence"] >= USUAL)
        traits = without_what_is_elsewhere(facts)
        return dataclasses.replace(question.told, parameters=tuple(parameters), traits=tuple(traits))

    def check(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        return check_actions(question.knowledge, (answer,), question.name, question.goal)

    def _measures(self, question: ActionSoFar) -> list[str]:
        """What is measured of the known actions."""
        return self._new(question, (p.name for action in question.known_actions for p in action.parameters))

    def _facts(self, question: ActionSoFar) -> list[str]:
        """What is said of some known action."""
        return self._new(question, (t.name for action in question.known_actions for t in action.traits if t.value is True))

    def _new(self, question: ActionSoFar, names: typing.Iterable[str]) -> list[str]:
        """Those that are not called like something else in this action."""
        return sorted(set(names) - {*question.kinds, *(slot.name for slot in question.told.new_slots)})

    def _units(self, question: ActionSoFar) -> list[str]:
        """Those that known actions are measured in, and what can be converted into them."""
        used = {p.unit for action in question.known_actions for p in action.parameters}
        return sorted((used | {unit for unit, (kept, _) in KEPT_IN.items() if kept in used}) - {None, *OF_MOVING})


def _or_null(form: dict[str, typing.Any]) -> dict[str, typing.Any]:
    return {"anyOf": [form, {"type": "null"}]}


# Whether it is a special case ----------------------------------------------------------------------------------------


class SpecialCaseContract(ActionStep):
    """Only if there is a known action that it could be a special case of."""

    is_needed = False
    rules = (
        "It is a special case if everything that is true of the other action is true of it too.",
        "Null if it only looks similar.",
    )

    def applies(self, question: ActionSoFar) -> bool:
        return bool(self._general(question))

    def choices(self, question: ActionSoFar) -> dict[str, str]:
        return {"known_actions": listed({d.name: d.summary for d in self._general(question)})}

    def request(self, question: ActionSoFar) -> str:
        return f"Is {question.told.name} a special case of one of these actions?"

    def schema(self, question: ActionSoFar) -> dict[str, typing.Any]:
        return record(special_case_of={"anyOf": [one_of(d.name for d in self._general(question)), {"type": "null"}]})

    def as_answer(self, question: ActionSoFar) -> dict[str, typing.Any]:
        return {"special_case_of": question.told.parent}

    def read(self, question: ActionSoFar, data: dict) -> ActionDescription:
        general = next((d for d in self._general(question) if d.name == data["special_case_of"]), None)
        return dataclasses.replace(question.told.without(general), parent=general.name) if general else question.told

    def check(self, question: ActionSoFar, answer: ActionDescription) -> list[str]:
        return check_actions(question.knowledge, (answer,), question.name, question.goal)

    def _general(self, question: ActionSoFar) -> list[ActionDescription]:
        """Those that were learned and whose roles it has, with things of the same sort."""
        knowledge, kinds = question.knowledge, question.kinds
        learned = [knowledge.action(name).described_by for name in knowledge.learned_actions if name != question.told.name]
        return [
            action
            for action in learned
            if all(r.name in kinds and knowledge.is_kind_of(kinds[r.name], r.kind) for r in action.roles)
        ]


STEPS: tuple[ActionStep, ...] = (
    WhoContract(), ChangesContract(), NeedsContract(), RepairsContract(), StepsContract(), PlayersContract(), BesidesContract(),
    SpecialCaseContract(),
)  # fmt: skip
"""In this order, since each builds on those before it."""
