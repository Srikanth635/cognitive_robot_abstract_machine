"""
Checks on a generated action before it becomes a class.  Each problem is a sentence that
can go back to whoever described the action.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
import typing

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.background import Trait
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.expressions import ExpressionError, evaluate, paths, requirement
from kr_systems.knowledge_systems.frames.frame_classes.fixed import contradicted
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, UnknownValue
from kr_systems.knowledge_systems.frames.frame_classes.generated import (
    ActionDescription,
    GeneratedAction,
    GeneratedExpectation,
    Goal,
    NewSlot,
    Role,
    DescribedStep,
)
from kr_systems.knowledge_systems.frames.frame_classes.movements import MOVEMENTS, PLACES
from kr_systems.knowledge_systems.frames.frame_classes.naming import CAMEL_CASE, SNAKE_CASE, is_same_property, root
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.frame_classes.situations import Relation, Situation, Terminal
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, accepted_kind
from kr_systems.knowledge_systems.frames.frame_classes.states import RoomState
from kr_systems.knowledge_systems.frames.frame_classes.stories import Story
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Aspect, Transition
from kr_systems.knowledge_systems.frames.frame_classes.units import OF_MOVING, unit_problem
from kr_systems.knowledge_systems.frames.frame_classes.values import choices
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.placing import misplaced
from kr_systems.knowledge_systems.frames.knowledge.plausibility import impossible, impossible_together

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.frame_classes.events import EventDescription, Possibility
    from kr_systems.knowledge_systems.frames.frame_classes.hints import Advice
    from kr_systems.knowledge_systems.frames.frame_classes.scenarios import ScenarioDescription
    from kr_systems.knowledge_systems.frames.frame_classes.scenes import SceneDescription
    from kr_systems.knowledge_systems.frames.frame_classes.situations import SituationDescription
    from kr_systems.knowledge_systems.frames.frame_classes.states import StateDescription
    from kr_systems.knowledge_systems.frames.frame_classes.stories import StoryDescription
    from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
    from kr_systems.knowledge_systems.frames.knowledge.topics import Told, Topic

HIDDEN = ("beliefs", "parts")
TARGET = ("target",)
LONGEST_STEP = 120
NOT_BEFORE = "{0} is in the frame after, so the frame before needs it as well, with null if it can be anything."


def role_kinds(action: type[Action]) -> dict[str, type[Frame]]:
    """
    The roles of an action class and what may play them, the robot included.  Without those of parts, which nobody
    has to fill.
    """
    kinds = {f.name: accepted_kind(action, f.name) for f in dataclasses.fields(action) if f.name not in HIDDEN}
    roles = {name: kind for name, kind in kinds.items() if isinstance(kind, type) and issubclass(kind, Frame)}
    return {name: kind for name, kind in roles.items() if name not in getattr(action, "part_roles", {})}


def roles_of_step(knowledge: KnowledgeBase, name: str) -> typing.Collection[str] | None:
    """The roles of a movement or action that a step can name, or None if there is no such thing."""
    if name in MOVEMENTS:
        return (*TARGET, *PLACES)
    if knowledge.knows_action(name):
        return role_kinds(knowledge.action(name)).keys()
    written = knowledge.describer.written_actions
    if name not in written:
        return None
    above = written[name].parent
    return {
        *TARGET, *(role.name for role in written[name].roles if not role.part_of),
        *(roles_of_step(knowledge, above) or () if above else ()),
    }  # fmt: skip


def check_actions(
    knowledge: KnowledgeBase,
    descriptions: tuple[ActionDescription, ...],
    name: str | None = None,
    goal: Goal | None = None,
) -> list[str]:
    """
    What is wrong with a new action, which comes last, and with the more general new ones it
    inherits from, which come before it.
    """
    if not descriptions:
        return ["There must be at least one action."]
    problems, before = [], None
    for description in descriptions:
        if before and description.parent != before.name:
            problems.append(f"The parent of {description.name} must be {before.name}, which was described for it.")
            break
        is_last = description is descriptions[-1]
        checker = ActionChecker(knowledge, description, general=before)
        problems += checker.check(name, goal) if is_last else checker.check(may_be_general=True)
        before = checker.description
    return problems


def check_action_so_far(
    knowledge: KnowledgeBase, description: ActionDescription, name: str | None = None, goal: Goal | None = None
) -> list[str]:
    """What is wrong with as much as there is of a new action, of which the steps are still missing."""
    return ActionChecker(knowledge, description).check(name, goal, may_be_general=True)


def check_event(knowledge: KnowledgeBase, description: EventDescription, name: str) -> list[str]:
    """What is wrong with a new event, as sentences.  Its roles, slots and expressions are like those of actions."""
    if any(role.name == "origin" for role in description.roles):
        return ["origin is always there, so it must not be among the roles."]
    if description.name in knowledge.events:
        return [f"{description.name} exists already."]
    problems = ActionChecker(knowledge, description.as_action(), is_event=True).check(name, may_be_general=True)
    known = {aspect.slot for aspect in description.before}
    problems += [NOT_BEFORE.format(p.slot) for p in description.possible if p.slot not in known]
    return problems or [
        p for possibility in description.possible for p in _check_possibility(knowledge, description, possibility)
    ]


def _check_possibility(knowledge: KnowledgeBase, description: EventDescription, possibility: Possibility) -> list[str]:
    """Whether it makes sense for every kind of thing that it is said to happen to."""
    if not possibility.chances:
        return [f"{possibility.slot}: there must be at least one chance."]
    general = next(role.kind for role in description.roles if role.name == "target")
    problems = []
    for chance in possibility.chances:
        is_material = knowledge.is_kind_of(chance.kind, "Material")
        if not is_material and not knowledge.is_kind_of(chance.kind, general):
            problems.append(f"{possibility.slot}: {chance.kind} is not a known {general}.")
            continue
        if not 0 <= chance.confidence <= 1:
            problems.append(f"{possibility.slot}: the confidence for {chance.kind} must be between 0 and 1.")
        kind = general if is_material else chance.kind
        roles = tuple(dataclasses.replace(r, kind=kind) if r.name == "target" else r for r in description.roles)
        before = Aspect(slot=possibility.slot, holds=None)
        after = Aspect(slot=possibility.slot, holds=str(possibility.becomes))
        given = GeneratedExpectation(condition=possibility.given, sentence="") if possibility.given else None
        as_certain = dataclasses.replace(
            description, roles=roles, before=(before,), after=(after,), expectations=(given,) if given else ()
        )
        problems += ActionChecker(knowledge, as_certain.as_action(), is_event=True).check(may_be_general=True)
    return list(dict.fromkeys(problems))


class ActionChecker:
    def __init__(
        self,
        knowledge: KnowledgeBase,
        description: ActionDescription,
        general: ActionDescription | None = None,
        is_event: bool = False,
    ):
        """
        :param general: what it inherits from, if the knowledge base does not have that yet.
        :param is_event: whether its expectations are for afterwards, and not for before.
        """
        if general is None and description.parent in knowledge.learned_actions:
            general = knowledge.action(description.parent).described_by
        self.knowledge = knowledge
        self.general = general
        self.description = description.completed_by(general) if general else description
        """With everything it inherits."""
        self.is_event = is_event
        self.problems: list[str] = []
        self.roles = {"robot": "Robot"} | {r.name: r.kind for r in self.description.roles}
        self.new_slots = {(s.kind, s.name): s for s in self.description.new_slots}

    def check(self, name: str | None = None, goal: Goal | None = None, may_be_general: bool = False) -> list[str]:
        """All problems, given the name it was asked for and what it has to bring about."""
        self._check_names(name)
        self._check_slots()
        self._check_parent()
        if not self.description.steps and not may_be_general:
            self._complain("There must be at least one step.")
        if self.problems:
            return self.problems  # the rest would only repeat them
        self._check_expressions()
        self._check_steps()
        self._check_traits()
        self._check_before_and_after(goal)
        if not self.problems:
            self._try_out()
        return self.problems

    def _complain(self, problem: str) -> None:
        self.problems.append(problem)

    def _check_names(self, name: str | None) -> None:
        d = self.description
        if name and d.name != name:
            self._complain(f"The action must be called {name}.")
        if not CAMEL_CASE.fullmatch(d.name):
            self._complain(f"{d.name!r} is not a CamelCase name.")
        elif self.knowledge.knows_action(d.name) or self.knowledge.knows(d.name):
            self._complain(f"{d.name} exists already.")
        names = [x.name for x in (*d.roles, *d.parameters)]
        for n in names:
            if (
                not SNAKE_CASE.fullmatch(n)
                or hasattr(Action, n)
                or hasattr(GeneratedAction, n)
                or n in ("robot", "beliefs", "described_by")
            ):
                self._complain(f"{n!r} cannot be used as a name.")
        for n in sorted({n for n in names if names.count(n) > 1}):
            self._complain(f"{n} is used twice.")
        if "target" not in self.roles:
            self._complain("There must be a role called target.")
        words = [w for r in d.roles for w in r.prepositions]
        for w in sorted({w for w in words if words.count(w) > 1}):
            both = " and ".join(r.name for r in d.roles if w in r.prepositions)
            self._complain(f"Two roles are introduced by {w!r}: {both}. Leave it to the one that it is usually said of.")

    def _check_slots(self) -> None:
        for role in self.description.roles:
            if not self.knowledge.knows(role.kind) or self.knowledge.is_provisional(role.kind):
                self._complain(f"{role.name}: {role.kind} is not a known class.")
            elif role.part_of or issubclass(self.knowledge.kind(role.kind), Part):
                self._check_part_role(role)
            if role.typical is not None and not CAMEL_CASE.fullmatch(role.typical):
                self._complain(f"{role.name}: {role.typical!r} is not a class name.")
            self._check_fits(role)
        for x in (*self.description.roles, *self.description.parameters):
            if not 0 <= x.confidence <= 1:
                self._complain(f"The confidence of {x.name} must be between 0 and 1.")
        for p in self.description.parameters:
            if problem := (
                unit_problem(p.name, p.unit)
                or impossible(p.name, p.typical, p.unit)
                or range_problem(p.name, p.typical, p.least, p.most)
            ):
                self._complain(problem)
        for s in self.description.new_slots:
            if not self.knowledge.knows(s.kind):
                self._complain(f"New slot {s.name}: {s.kind} is not a known class.")
            elif not SNAKE_CASE.fullmatch(s.name) or hasattr(self.knowledge.kind(s.kind), s.name):
                self._complain(f"{s.kind} cannot get a new slot {s.name}, because it has something of that name.")
            elif problem := unit_problem(f"New slot {s.name}", s.unit) or said_already(self.knowledge, s):
                self._complain(problem)

    def _check_fits(self, role: Role) -> None:
        """Whether what is said to be of use for a role can play it, and is no contradiction to what usually does."""
        knowledge, is_a = self.knowledge, self.knowledge.is_a_on_file
        fitting = [name for name in role.fits if is_a(name, role.kind)]
        for name in role.fits:  # one that nobody has heard of does no harm next to others
            if name not in fitting and knowledge.knows(name):
                self._complain(f"{role.name}: {name} is not a {role.kind}, so it does not belong in fits.")
        is_new = role.typical in role.fits  # like what is usual, it can be described when it is needed
        if role.fits and not fitting and not is_new and self.description.origin != "handwritten":
            self._complain(f"{role.name}: there is no known {role.kind} among {', '.join(role.fits)}.")
        if role.fits and role.typical and is_a(role.typical, role.kind):
            if not any(is_a(role.typical, name) for name in role.fits):
                self._complain(f"{role.name}: {role.typical} is what is usual, so fits has to say so as well.")

    def _check_part_role(self, role: Role) -> None:
        if self.is_event:
            self._complain(f"{role.name}: an event is about whole things, not about their parts.")
        elif not role.part_of:
            self._complain(f"{role.name}: {role.kind} is a part, so part_of has to say of what.")
        elif role.part_of == "robot" or role.part_of not in self.roles or role.part_of == role.name:
            self._complain(f"{role.name}: there is no other role {role.part_of} that it can be a part of.")
        elif not issubclass(self.knowledge.kind(role.kind), Part):
            self._complain(f"{role.name}: {role.kind} is no kind of Part, so it cannot be a part of something.")
        elif role.prepositions or role.typical:
            self._complain(
                f"{role.name} comes with the {role.part_of}, so it has no prepositions and no typical class."
            )

    def _check_parent(self) -> None:
        """Whether it can stand in for what it inherits from."""
        d = self.description
        if d.parent and not self.general:
            self._complain(f"{d.parent} is not a generated action, so nothing can be inherited from it.")
        for role in self.general.roles if self.general else ():
            narrower, wider = self.roles[role.name], role.kind
            is_known = self.knowledge.knows(narrower) and self.knowledge.knows(wider)  # or that is a complaint already
            if is_known and not self.knowledge.is_kind_of(narrower, wider):
                self._complain(f"{role.name} is a {wider} in {d.parent}, so it has to be one here, unlike {narrower}.")

    def _path_problem(self, path: list[str]) -> str | None:
        """Why a path like target.weight leads nowhere, or None."""
        first, *rest = path
        numbers = {x.name for x in self.description.parameters}
        if first in numbers:
            return f"{first} is a number and has no slots." if rest else None
        if first not in self.roles:
            return f"There is no {first} in {self.description.name}."
        kind = self.knowledge.kind(self.roles[first])
        for position, name in enumerate(rest):
            if any((k.__name__, name) in self.new_slots for k in kind.lineage()):
                return None if position == len(rest) - 1 else f"{name} has no slots."
            if name not in self.knowledge.slots(kind):
                if position == len(rest) - 1 and self._is_known_of_some(kind, name):
                    return None
                return f"{kind.__name__} has no slot {name}. Add it to new_slots if it is needed."
            if position < len(rest) - 1:
                inner = self.knowledge.parts(kind).get(name) or accepted_kind(kind, name)
                if not issubclass(inner, Frame):
                    return f"{name} has no slots."
                kind = inner
        return None

    def _is_known_of_some(self, kind: type[Entity], slot: str) -> bool:
        """Whether it is background knowledge of a special case.  For the others, nobody can tell then."""
        return any(
            slot in self.knowledge.slots(special) for special in self.knowledge.kinds if issubclass(special, kind)
        )

    def _check_expression(self, text: str) -> None:
        try:
            mentioned = paths(text)
        except ExpressionError as error:
            self._complain(str(error))
            return
        for path in mentioned:
            if problem := self._path_problem(path):
                self._complain(f"{text!r}: {problem}")

    def _check_expressions(self) -> None:
        for x in self.description.expectations:
            self._check_expression(x.condition)
            if x.otherwise:
                self._check_repair(x)

    def _check_repair(self, expectation: GeneratedExpectation) -> None:
        """Whether the action that is to make a condition true is given things that can play its roles."""
        condition, repair = expectation.condition, expectation.otherwise
        if not CAMEL_CASE.fullmatch(repair.action) or repair.action == self.description.name:
            self._complain(f"{repair.action!r} cannot repair {condition!r}.")
        is_known = self.knowledge.knows_action(repair.action)
        kinds = role_kinds(self.knowledge.action(repair.action)) if is_known else {}
        for role in sorted({other.name for other in repair.others} - set(kinds)) if is_known else ():
            self._complain(f"Repair of {condition!r}: {repair.action} has no role {role}.")
        for role, text in (("target", repair.target), *((other.name, other.value) for other in repair.others)):
            path = text.split(".")
            leads_nowhere = path[0] not in self.roles or self._path_problem(path) is not None
            if leads_nowhere or (len(path) > 1 and path[-1] != "location"):
                self._complain(f"Repair of {condition!r}: {text} is not a thing.")
            elif problem := self._misfit(path, kinds.get(role)):
                self._complain(f"Repair of {condition!r}: {problem.format(action=repair.action, role=role)}")

    def _misfit(self, path: list[str], wanted: type[Frame] | None) -> str | None:
        """
        Why a thing cannot play a role in another action, or None.  A part never can: the other
        action is about the whole, and finds the part by itself.

        :param wanted: what has to play the role, if the action is known.
        """
        role = next((role for role in self.description.roles if role.name == path[0]), None)
        if role and role.part_of and len(path) == 1:
            return f"the {{role}} of {{action}} has to be the whole thing, so {role.part_of} and not {role.name}."
        kind = self.knowledge.kind(self.roles[path[0]]) if len(path) == 1 else Surface
        if wanted is None or issubclass(kind, wanted) or issubclass(wanted, kind):
            return None  # what is only known in general may still be one
        return f"the {{role}} of {{action}} has to be a {wanted.__name__}, unlike {'.'.join(path)}."

    def _check_steps(self) -> None:
        """Each does something that is known with things that are known.  The numbers of an action have places of their own."""
        for step in self.description.steps:
            words = step.words
            if not words.strip() or len(words) > LONGEST_STEP:
                self._complain(f"The step {words[:40]!r} must be a short phrase.")
            elif re.search(r"\d", words):
                self._complain(f"The step {words!r} must not have numbers in it. A typical measure is a parameter.")
            if step.until is not None:
                self._check_expression(step.until)
            if step.action is not None:
                self._check_what_is_done(step)

    def _check_what_is_done(self, step: DescribedStep) -> None:
        roles = roles_of_step(self.knowledge, step.action)
        if step.action == self.description.name:
            self._complain(f"The step {step.words!r}: {step.action} cannot be a step of itself.")
        elif roles is None:
            self._complain(f"The step {step.words!r}: {step.action} is neither a known action nor a movement.")
            return
        names = [role.name for role in step.roles]
        for name in sorted({name for name in names if names.count(name) > 1}):
            self._complain(f"The step {step.words!r}: {name} is given twice.")
        for role in step.roles:
            if roles is not None and role.name not in roles:
                self._complain(f"The step {step.words!r}: {step.action} has no role {role.name}. It has {', '.join(sorted(roles))}.")
            elif CAMEL_CASE.fullmatch(role.value):
                if not (self.knowledge.knows(role.value) or role.value in self.knowledge.describer.kind_names):
                    self._complain(f"The step {step.words!r}: {role.value} is not a known class.")
            elif role.value not in self.roles:
                self._complain(f"The step {step.words!r}: {role.value} is neither a role of the action nor a class.")

    def _check_traits(self) -> None:
        d = self.description
        taken = {"target", "origin", *(x.name for x in (*d.roles, *d.parameters))}
        inherited = {trait.name for trait in self.general.traits} if self.general else set()
        self.problems += check_traits(d.traits, taken - inherited, Action)

    def _check_before_and_after(self, goal: Goal | None) -> None:
        d = self.description
        for title, aspects in (("before", d.before), ("after", d.after)):
            for aspect in aspects:
                path = aspect.slot.split(".")
                if len(path) != 2 or path[0] not in self.roles:
                    self._complain(f"The frame {title}, {aspect.slot}: this must be a slot of a role.")
                elif problem := self._path_problem(path):
                    self._complain(f"The frame {title}, {aspect.slot}: {problem}")
                elif path[1] in self.knowledge.kind(self.roles[path[0]]).shares:
                    whole = next(role.part_of for role in self.description.roles if role.name == path[0])
                    self._complain(f"The frame {title}: {aspect.slot} is the same as {whole}.{path[1]}, so say that.")
                if aspect.holds is not None:
                    self._check_expression(aspect.holds)
        if self.problems:
            return
        before = {aspect.slot: aspect.holds for aspect in d.before}
        for condition in () if self.is_event else (x.condition for x in d.expectations):
            slot, held = requirement(condition) or (None, None)
            if slot and before.setdefault(slot, held) not in (held, None):
                self._complain(f"The frame before says that {slot} is {before[slot]}, but {condition} is expected.")
        for aspect in d.after:
            if aspect.slot not in before:
                self._complain(NOT_BEFORE.format(aspect.slot))
        if goal and not makes(d.transition, goal):
            self._complain(
                f"The frame after must have {goal.value} for target.{goal.slot}, and the frame before must not."
            )

    def _try_out(self) -> None:
        """Evaluate everything on made-up things, to find expressions that mix up types."""
        kind = self.description.make_class(self.knowledge.kind)
        things = {name: self.knowledge.kind(role)() for name, role in self.roles.items()}
        for name, thing in things.items():
            for slot_name, slot in self.knowledge.slots(type(thing)).items():
                if getattr(thing, slot_name, None) is None and slot_name != "location" and not slot.is_part:
                    expected = self.knowledge.value_type(type(thing), slot_name)
                    setattr(thing, slot_name, {bool: True, str: slot.typical}.get(expected, 1.0))
            for (owner, slot_name), slot in self.new_slots.items():
                if issubclass(type(thing), self.knowledge.kind(owner)):
                    setattr(thing, slot_name, True if slot.yes_or_no else 1.0)
        action = kind(**things)
        texts = [(x.condition, bool) for x in self.description.expectations]
        texts += [(step.until, bool) for step in self.description.steps if step.until]
        for aspect in (*self.description.before, *self.description.after):
            role, _, name = aspect.slot.partition(".")
            if aspect.holds is not None:
                texts.append((aspect.holds, type(getattr(things[role], name)) if name != "location" else Frame))
        for text, expected in texts:
            try:
                value = evaluate(text, action)
            except UnknownValue:
                continue  # depends on where things are
            except ExpressionError as error:
                self._complain(str(error))
                continue
            if not isinstance(value, expected):
                self._complain(f"{text!r} must give a {expected.__name__}.")


def check_traits(
    traits: typing.Iterable[Trait], taken: typing.Collection[str], frame: type[Frame] = Frame
) -> list[str]:
    """
    What is wrong with background knowledge, as sentences.

    :param taken: names that already mean something for the frame.
    """
    traits, problems = list(traits), []
    names = [trait.name for trait in traits]
    problems += [f"The trait {n} is given twice." for n in sorted({n for n in names if names.count(n) > 1})]
    for trait in traits:
        if not SNAKE_CASE.fullmatch(trait.name):
            problems.append(f"{trait.name!r} is not a snake_case name for a trait.")
        elif trait.name in taken or hasattr(frame, trait.name):
            problems.append(f"{trait.name} cannot be a trait, because the frame has something of that name.")
        if not 0 <= trait.confidence <= 1:
            problems.append(f"The confidence of the trait {trait.name} must be between 0 and 1.")
        if trait.unit in OF_MOVING:
            problems.append(f"The trait {unit_problem(trait.name, trait.unit)}")
        elif problem := impossible(trait.name, trait.value, trait.unit, frame):
            problems.append(f"The trait {problem}")
        elif problem := range_problem(trait.name, trait.value, trait.least, trait.most):
            problems.append(f"The trait {problem}")
        if isinstance(trait.value, str) and not trait.value.strip():
            problems.append(f"The trait {trait.name} needs a value.")
    return problems


def check_background(knowledge: KnowledgeBase, frame: str, traits: tuple[Trait, ...]) -> list[str]:
    """What is wrong with what somebody says of a frame that there is already."""
    kind = knowledge.any_frame(frame)
    known = knowledge.slots(kind)
    taken = {name for name, slot in known.items() if not slot.is_background}
    problems = check_traits(traits, taken, kind)
    if issubclass(kind, Entity):
        problems += _clashes(knowledge, traits, kind)
    for trait in traits:
        if trait.name in known and trait.name not in taken and not _is_alike(known[trait.name], trait):
            problems.append(f"{trait.name} is of another type or unit so far: {known[trait.name]}.")
    return problems


def _clashes(knowledge: KnowledgeBase, traits: typing.Iterable[Trait], kind: type[Entity]) -> list[str]:
    """
    Which traits are a slot in the frame of an event, an action or a state, but mean something else there, or what is
    so just now.  Things get such a slot only once it is needed, so it is not among theirs yet.
    """
    problems = []
    for trait in traits:
        slot, new = knowledge.described_slot(trait.name, kind.__name__), trait.as_slot("")
        if slot is None:
            continue
        if slot.transient:
            problems.append(
                f"{trait.name} is what a {slot.kind} is like at one moment, so it cannot be a trait. Leave it out, or "
                f"give what always holds another name."
            )
        elif (slot.yes_or_no, False) != (new.yes_or_no, new.is_text) or slot.unit != trait.unit:
            meant = "true or false" if slot.yes_or_no else f"a number{f' in {slot.unit}' if slot.unit else ''}"
            problems.append(f"{trait.name} is {meant} for every {slot.kind}. Give anything else another name.")
    return problems


def _is_alike(slot: Slot, trait: Trait) -> bool:
    new = trait.as_slot("")
    return (slot.yes_or_no, slot.is_text) == (new.yes_or_no, new.is_text)


def check_scene(
    knowledge: KnowledgeBase, description: SceneDescription, name: str | None, surfaces: typing.Collection[str]
) -> list[str]:
    """
    What is wrong with the description of a sort of room, as sentences.

    :param surfaces: the kinds of surface that are in the room it was asked about.
    """
    if name and description.name != name:
        return [f"The room must be called {name}."]
    if not CAMEL_CASE.fullmatch(description.name):
        return [f"{description.name!r} is not a CamelCase name."]
    try:
        knowledge.any_frame(description.name)
        return [f"{description.name} exists already."]
    except KeyError:
        pass
    problems = [] if description.surfaces else ["A room has at least one usual surface."]
    usual = [surface.kind for surface in description.surfaces]
    problems += [f"{n} is listed twice." for n in sorted({n for n in usual if usual.count(n) > 1})]
    for surface in description.surfaces:
        if not CAMEL_CASE.fullmatch(surface.kind):
            problems.append(f"{surface.kind!r} is not a CamelCase name.")
        elif knowledge.knows(surface.kind) and not knowledge.is_kind_of(surface.kind, "Surface"):
            problems.append(f"{surface.kind} is not a surface.")
        if not 0 <= surface.confidence <= 1:
            problems.append(f"The confidence of {surface.kind} must be between 0 and 1.")
    for kept in description.storage:
        if not knowledge.is_kind_of(kept.kind, Item.__name__):
            problems.append(f"{kept.kind} is not a known class of things.")
        if kept.surface not in usual:
            problems.append(f"{kept.surface} is not among the usual surfaces, so nothing can be kept there.")
    if name is None and not set(usual) & set(surfaces):
        problems.append(f"The room has these surfaces, so they have to be among the usual ones: {', '.join(surfaces)}.")
    return problems + check_traits(description.traits, usual)


def said_already(knowledge: KnowledgeBase, new: NewSlot) -> str | None:
    """
    Why a new yes-or-no slot is not needed, or None if it is.  If one frame spoke of open and another of closed, what
    the one brings about would be of no use to the other.
    """
    if not new.yes_or_no:
        return None
    family = [kind for kind in knowledge.kinds if knowledge.is_kind_of(kind.__name__, new.kind)]
    parts = [kind for kind in knowledge.kinds if kind.shares]
    for kind in (knowledge.kind(new.kind), *family, *parts):
        for name, slot in knowledge.slots(kind).items():
            if kind in parts and name not in kind.shares:
                continue
            is_yes_or_no = not slot.is_part and knowledge.value_type(kind, name) is bool
            if name != new.name and is_yes_or_no and is_same_property(name, new.name):
                says = "says the same" if root(name)[1] == root(new.name)[1] else "says the opposite"
                return f"{new.name} is not needed, because {kind.__name__} has {name}, which {says}. Use that."
    return None


def check_slot(knowledge: KnowledgeBase, new: NewSlot, name: str, kind: str) -> list[str]:
    """What is wrong with the description of something that a thing was said to be, as sentences."""
    if new.name != name:
        return [f"The slot must be called {name}."]
    if not knowledge.knows(new.kind):
        return [f"{new.kind} is not a known class."]
    if not knowledge.is_kind_of(kind, new.kind):
        return [f"It was said of a {kind}, so the slot must be one of {kind} or of something more general."]
    if hasattr(knowledge.kind(new.kind), name):
        return [f"{new.kind} has something called {name} already."]
    return [] if new.yes_or_no else [f"{name} is either true or not."]


def makes(transition: Transition, goal: Goal) -> bool:
    """Whether a yes-or-no slot of the target is what it should be in the frame after, and not in the one before."""
    return any((e.slot, e.becomes) == (f"target.{goal.slot}", str(goal.value)) for e in transition.changes)


def brings_about(action: type[Action], goal: Goal, kind: type[Entity]) -> bool:
    """Whether an action makes a slot of such a target take a value."""
    accepted = role_kinds(action).get("target")
    return accepted is not None and issubclass(kind, accepted) and makes(action.transition(), goal)


def describable_slots(knowledge: KnowledgeBase, kind: type[Entity]) -> dict[str, Slot]:
    """What the description of a new kind can have defaults for."""
    learned = {s.name for slots in knowledge.learned_slots.values() for s in slots}
    declared = {field.name for field in dataclasses.fields(kind)}
    return {
        name: slot
        for name, slot in knowledge.slots(kind).items()
        if not slot.transient and not slot.is_part and (name in declared or name not in learned)
    }


def check_kinds(
    knowledge: KnowledgeBase, descriptions: tuple[Description, ...], name: str, bound: type[Entity]
) -> list[str]:
    """
    What is wrong with a new kind, which comes last, and with a new class between it and the known
    ones, which comes before it.

    :param bound: what the new kind has to be, because of the role it plays.
    """
    if descriptions[-1].name != name:
        return [f"The new kind must be called {name}."]
    top = descriptions[0].parent
    if not knowledge.is_kind_of(top, bound.__name__):
        return [f"The parent {top} is not a known {bound.__name__}."]
    if knowledge.knows(name) and knowledge.is_kind_of(top, name):  # it is asked about again once it was seen
        return [f"{name} cannot be a kind of itself, so the parent must be another class than {top}."]
    problems, kind = [], knowledge.kind(top)
    for between, below in itertools.pairwise(descriptions):
        if below.parent != between.name:
            problems.append(f"The parent of {below.name} must be {between.name}.")
        if not CAMEL_CASE.fullmatch(between.name):
            problems.append(f"{between.name!r} is not a CamelCase name.")
        if between.name == name or knowledge.knows(between.name) or knowledge.knows_action(between.name):
            problems.append(f"{between.name} exists already, so it cannot be a new class in between.")
    for description in descriptions:
        slots = describable_slots(knowledge, kind)
        for slot, default in description.defaults.items():
            if slot not in slots:
                problems.append(f"{description.name}: there is no slot {slot}.")
            elif problem := _default_problem(knowledge, knowledge.value_type(kind, slot), slot, default):
                problems.append(f"{description.name}: {problem}")
        given = {slot: default.value for slot, default in description.defaults.items()}
        said = given | {trait.name: trait.value for trait in description.traits}
        for slot, always in contradicted(kind, said).items():
            problems.append(
                f"{description.name}: {slot} is always {Slot().describe(always)} for a {kind.__name__}, and not {Slot().describe(said[slot])}. "
                f"Leave it out, or choose another parent."
            )
        for slot, value in given.items():
            if slot in slots and (problem := impossible(slot, value, slots[slot].unit, kind)):
                problems.append(f"{description.name}: {problem}")
        if not problems and (problem := impossible_together(given)):
            problems.append(f"{description.name}: {problem}")
        problems += _check_parts(knowledge, description, kind)
        inherited = {n for n, slot in knowledge.slots(kind).items() if not slot.is_background}
        taken = inherited | {part.name for part in description.parts}
        problems += [f"{description.name}: {p}" for p in check_traits(description.traits, taken, kind)]
        problems += [f"{description.name}: {p}" for p in _clashes(knowledge, description.traits, kind)]
        if not problems:
            kind = description.make_class(kind)  # the next one inherits from it
    return problems or misplaced(knowledge, descriptions)


def check_told(knowledge: KnowledgeBase, name: str, frame: type[Entity], told: Told, topic: Topic) -> list[str]:
    """
    What is wrong with what somebody says of a kind of thing on one topic, as sentences.

    :param frame: its class, or that of its parent as long as it has none.
    """
    problems, slots = [], describable_slots(knowledge, frame)
    for slot, default in told.defaults.items():
        if slot not in slots or slot not in topic.slots:
            problems.append(f"{slot} is not asked for here.")
        elif (problem := _default_problem(knowledge, knowledge.value_type(frame, slot), slot, default)) or (
            problem := impossible(slot, default.value, slots[slot].unit, frame)
        ):
            problems.append(problem)
    known = knowledge.slots(frame)
    problems += check_traits(told.traits, {n for n, slot in known.items() if not slot.is_background}, frame)
    problems += _clashes(knowledge, told.traits, frame)
    problems += _check_parts(knowledge, _nothing_but(name, frame, told), frame)
    for cue in told.cues:
        if not SNAKE_CASE.fullmatch(cue.sign) or not SNAKE_CASE.fullmatch(cue.slot):
            problems.append(f"{cue.sign!r} and {cue.slot!r} have to be snake_case names.")
        if cue.slot in known and knowledge.value_type(frame, cue.slot) is not bool:
            problems.append(f"{cue.slot} is no truth value, so nothing that is seen can tell that it is one.")
        if not 0 <= cue.how_likely <= 1:
            problems.append(f"How likely {cue.slot} follows from {cue.sign} must be between 0 and 1.")
    for advice in told.advice:
        problems += _advice_problems(knowledge, name, frame, advice)
    for enquiry in told.enquiries:
        if not SNAKE_CASE.fullmatch(enquiry.slot):
            problems.append(f"{enquiry.slot!r} is not a snake_case name.")
        problems += [f"There is no action {action}." for action in enquiry.before if not knowledge.knows_action(action)]
        if not enquiry.question.strip().endswith("?"):
            problems.append(f"{enquiry.question!r} is not a question.")
    return problems


def check_value(knowledge: KnowledgeBase, frame: str, slot: Slot, default: Default) -> list[str]:
    """
    What is wrong with what somebody says is usual for one slot, as sentences.

    :param slot: as the frame has it, or as other frames have it that such things could have as well.
    """
    kind = knowledge.any_frame(frame)
    known = knowledge.slots(kind)
    if slot.name not in known:
        trait = Trait(
            name=slot.name,
            value=default.value,
            confidence=default.confidence,
            unit=slot.unit,
            least=default.least,
            most=default.most,
        )
        expected = str if slot.is_text else bool if slot.yes_or_no else float
        if not isinstance(default.value, expected):
            return [f"{slot.name} must be a {expected.__name__}."]
        return check_background(knowledge, frame, (trait,))
    problem = _default_problem(knowledge, knowledge.value_type(kind, slot.name), slot.name, default)
    problem = problem or impossible(slot.name, default.value, slot.unit, kind)
    if not problem and isinstance(default.value, float):
        sizes = {name: each.typical for name, each in known.items() if each.typical is not None}
        problem = impossible_together(sizes | {slot.name: default.value})
    against = contradicted(kind, {slot.name: default.value})
    always = [f"{name} is always {Slot().describe(value)} for a {frame}." for name, value in against.items()]
    return [problem, *always] if problem else always


def _advice_problems(knowledge: KnowledgeBase, name: str, frame: type[Entity], advice: Advice) -> list[str]:
    if advice.instead == name or not knowledge.knows(advice.instead):
        return [f"{advice.instead} is no other known class."]
    if advice.slot not in knowledge.slots(frame):
        return [f"There is no slot {advice.slot}."]
    allowed = {bool: ("yes", "no"), float: ("more", "less")}.get(knowledge.value_type(frame, advice.slot))
    if allowed and advice.direction not in allowed:
        return [f"{advice.slot} can only be {' or '.join(allowed)}, not {advice.direction}."]
    return []


def _nothing_but(name: str, frame: type[Entity], told: Told) -> Description:
    return Description(
        name=name, parent=frame.__name__, summary="", origin=Origin.MODEL, defaults=told.defaults, parts=told.parts
    )


def _check_parts(knowledge: KnowledgeBase, description: Description, top: type[Entity]) -> list[str]:
    problems, inherited = [], knowledge.parts(top)
    has_already = {name for name, slot in knowledge.slots(top).items() if slot.is_part}  # whether that is known or not
    names = [part.name for part in description.parts]
    problems += [f"{n} is used twice." for n in sorted({n for n in names if names.count(n) > 1})]
    for part in description.parts:
        if not SNAKE_CASE.fullmatch(part.name) or part.name not in has_already and hasattr(top, part.name):
            problems.append(f"{part.name!r} cannot be the name of a part.")
        if not 0 <= part.confidence <= 1:
            problems.append(f"The confidence of the {part.name} must be between 0 and 1.")
        if not CAMEL_CASE.fullmatch(part.kind):
            problems.append(f"{part.kind!r} is not a CamelCase name.")
        elif knowledge.knows(part.kind) and not knowledge.is_kind_of(part.kind, Part.__name__):
            problems.append(f"{part.kind} is no kind of Part.")
        elif part.name in inherited and not knowledge.is_kind_of(part.kind, inherited[part.name].__name__):
            problems.append(f"The {part.name} of a {top.__name__} is a {inherited[part.name].__name__}.")
    return [f"{description.name}: {problem}" for problem in problems]


def _default_problem(knowledge: KnowledgeBase, expected: type, slot: str, default: Default) -> str | None:
    if not isinstance(default.value, expected):
        return f"{slot} must be a {expected.__name__}."
    if slot == "location" and not knowledge.is_kind_of(default.value, "Surface"):
        return f"{default.value} is not a known surface."
    if words := choices(slot):
        for value in (default.value, *(value for value, _ in default.others)):
            if value not in words:
                return f"{slot} has to be one of {', '.join(words)}, and not {value}."
    if isinstance(default.value, float) and default.value <= 0:
        return f"{slot} must be positive."
    if not 0 <= default.confidence <= 1:
        return f"The confidence of {slot} must be between 0 and 1."
    return range_problem(slot, default.value, default.least, default.most)


WIDEST = 20
"""How many times the least the most may be.  A frame that everything fits says nothing."""


def range_problem(name: str, typical: Value, least: float | None, most: float | None) -> str | None:
    """What is wrong with what a number usually lies between, as a sentence."""
    if least is None and most is None:
        return None
    if not isinstance(typical, float):
        return f"{name} is no number, so it has neither least nor most."
    if least is None or most is None:
        return f"{name} needs both least and most, or neither."
    if not least <= typical <= most:
        return f"{name} is usually {typical:g}, which has to be between its least, {least:g}, and its most, {most:g}."
    if typical > 0 and least < 0:
        return f"{name} cannot be less than nothing."
    if most > WIDEST * least > 0:
        return (
            f"{name} from {least:g} to {most:g} takes in nearly everything. Say what nine out of ten lie between, with a most that is "
            f"no more than {WIDEST} times the least."
        )
    if least == most:
        return f"{name} is not always exactly {typical:g}. Say what it lies between."
    return None


def check_state(knowledge: KnowledgeBase, description: StateDescription, word: str) -> list[str]:
    """What is wrong with the description of how a room should be, as sentences."""
    if description.word != word:
        return [f"The word must be {word}."]
    if not re.fullmatch(r"[a-z]+", word):
        return ["The word must be one word in lower case."]
    if description.parent is not None:
        if description.parent not in knowledge.states:
            return [f"The parent {description.parent} is not a known state."]
        description = description.completed_by(knowledge.state_or_new(description.parent).described_by)
    if not description.rules:
        return ["There must be at least one rule."]
    problems = _check_goal_slots(knowledge, description)
    if problems:
        return problems
    names = [slot.name for slot in description.slots]
    problems = [f"{p!r} must be in lower case." for p in description.phrases if not re.fullmatch(r"[a-z0-9 ]+", p)]
    for rule in description.rules:
        if not knowledge.is_kind_of(rule.kind, Item.__name__) and not knowledge.is_kind_of(rule.kind, "Surface"):
            problems.append(f"A rule must be about a known Item or Surface, unlike {rule.kind}.")
            continue
        if rule.partner and not knowledge.knows(rule.partner):
            problems.append(f"The partner {rule.partner} is not a known class.")
            continue
        problems += ActionChecker(knowledge, description.rule_as_action(rule)).check(may_be_general=True)
    problems += check_traits(description.traits, names, RoomState)
    return list(dict.fromkeys(problems))


def _check_goal_slots(knowledge: KnowledgeBase, description: StateDescription) -> list[str]:
    problems = []
    names = [slot.name for slot in description.slots]
    problems += [f"{n} is used twice." for n in sorted({n for n in names if names.count(n) > 1})]
    terminals = {t for name in knowledge.situations for t in knowledge.situation(name).terminals}
    for slot in description.slots:
        is_taken = slot.name != "place" and hasattr(RoomState, slot.name)
        if (
            not SNAKE_CASE.fullmatch(slot.name)
            or is_taken
            or slot.name in ("target", "home", "partner", "rule", "robot")
        ):
            problems.append(f"{slot.name!r} cannot be the name of a slot.")
        if not knowledge.is_kind_of(slot.kind, "Surface"):
            problems.append(f"{slot.name}: {slot.kind} is not a known surface.")
        elif slot.typical and not knowledge.is_kind_of(slot.typical, slot.kind):
            problems.append(f"{slot.name}: {slot.typical} is not a known {slot.kind}.")
        if not 0 <= slot.confidence <= 1:
            problems.append(f"The confidence of {slot.name} must be between 0 and 1.")
        if slot.filled_by and slot.filled_by not in terminals:
            problems.append(f"{slot.name}: no situation has a terminal {slot.filled_by}.")
    return problems


def check_situation(knowledge: KnowledgeBase, description: SituationDescription) -> list[str]:
    """What is wrong with the description of a situation, as sentences."""
    name = description.name
    if not CAMEL_CASE.fullmatch(name):
        return [f"{name!r} is not a CamelCase name."]
    if name in knowledge.situations or knowledge.knows(name) or knowledge.knows_action(name):
        return [f"{name} exists already."]
    if description.parent and description.parent not in knowledge.situations:
        return [f"The parent {description.parent} is not a known situation."]
    if not description.terminals:
        return ["There must be at least one terminal."]
    names = [terminal.name for terminal in description.terminals]
    problems = [f"{n} is used twice." for n in sorted({n for n in names if names.count(n) > 1})]
    if description.next and description.next not in knowledge.situations:
        problems.append(f"{description.next} is not a known situation, so it cannot come next.")
    problems += [f"{aim} is not a known state of a room." for aim in description.aims if aim not in knowledge.states]
    for t in description.terminals:
        if not SNAKE_CASE.fullmatch(t.name) or hasattr(Situation, t.name) or t.name == "next":
            problems.append(f"{t.name!r} cannot be the name of a terminal.")
        if not 0 <= t.confidence <= 1:
            problems.append(f"The confidence of {t.name} must be between 0 and 1.")
        if t.place and not knowledge.is_kind_of(t.place, "Surface"):
            problems.append(f"{t.name}: {t.place} is not a known surface.")
        if knowledge.knows(t.kind) and not knowledge.is_provisional(t.kind):
            problems += ActionChecker(knowledge, description.terminal_as_action(t)).check(may_be_general=True)
        elif t.given or not CAMEL_CASE.fullmatch(t.kind):
            problems.append(f"{t.name}: {t.kind} is not a known class, so nothing can be said about its slots.")
    parent = knowledge.situation(description.parent) if description.parent else Situation
    terminals = parent.terminals | {t.name: t for t in description.terminals}
    problems += [p for relation in description.relations for p in _check_relation(knowledge, terminals, relation)]
    if not any(t.expected for t in description.terminals) and not description.parent:
        problems.append("Something has to be expected there, not only missing.")
    return list(dict.fromkeys(problems))


def _check_relation(knowledge: KnowledgeBase, terminals: dict[str, Terminal], relation: Relation) -> list[str]:
    try:
        names = relation.terminals
    except ExpressionError as error:
        return [str(error)]
    if len(names) < 2:
        return [f"{relation.condition!r} must be about two terminals, or more."]
    if unknown := [name for name in names if name not in terminals]:
        return [f"{relation.condition!r}: there is no terminal {name}." for name in unknown]
    kinds = {name: terminals[name].kind for name in names}
    general = {n: k if knowledge.knows(k) and not knowledge.is_provisional(k) else "Item" for n, k in kinds.items()}
    return ActionChecker(knowledge, relation.as_action(general)).check(may_be_general=True)


def check_story(knowledge: KnowledgeBase, description: StoryDescription) -> list[str]:
    """What is wrong with the description of a story, as sentences."""
    name = description.name
    if not CAMEL_CASE.fullmatch(name):
        return [f"{name!r} is not a CamelCase name."]
    if name in {*knowledge.stories, *knowledge.situations, *knowledge.events}:
        return [f"{name} exists already."]
    if knowledge.knows(name) or knowledge.knows_action(name):
        return [f"{name} exists already."]
    if description.parent and description.parent not in knowledge.stories:
        return [f"The parent {description.parent} is not a known story."]
    names = [stage.name for stage in description.stages]
    problems = [f"{n} is used twice." for n in sorted({n for n in names if names.count(n) > 1})]
    if description.parent:
        general = knowledge.story(description.parent).described_by
        for stage in description.stages:
            wider = next((s.frame for s in general.stages if s.name == stage.name), stage.frame)
            if not knowledge.is_case_of(stage.frame, wider):
                problems.append(f"{stage.name} is {wider} in {description.parent}, so it has to be one here.")
        description = description.completed_by(general)
    if len(description.stages) < 2:
        problems.append("A story has at least two stages.")
    roles = {role.name: role.kind for role in description.roles}
    for role, kind in roles.items():
        if not SNAKE_CASE.fullmatch(role) or role in names:
            problems.append(f"{role!r} cannot be the name of a role.")
        if not knowledge.knows(kind):
            problems.append(f"{role}: {kind} is not a known class.")
    for stage in description.stages:
        if not SNAKE_CASE.fullmatch(stage.name) or hasattr(Story, stage.name):
            problems.append(f"{stage.name!r} cannot be the name of a stage.")
        if not 0 <= stage.confidence <= 1:
            problems.append(f"The confidence of {stage.name} must be between 0 and 1.")
        terminals = _what_can_be_shared(knowledge, stage.frame)
        if terminals is None:
            problems.append(f"{stage.name}: {stage.frame} is no known situation, event, action or end state.")
            continue
        for casting in stage.shares:
            if casting.role not in roles:
                problems.append(f"{stage.name}: the story has no role {casting.role}.")
            if casting.terminal.removesuffix(".location") not in terminals:
                problems.append(f"{stage.name}: {stage.frame} has no {casting.terminal}.")
    return list(dict.fromkeys(problems))


def _what_can_be_shared(knowledge: KnowledgeBase, frame: str) -> set[str] | None:
    """The terminals or roles of a stage, or None if a story cannot have such a one."""
    if frame in knowledge.situations:
        return set(knowledge.situation(frame).terminals)
    if frame in knowledge.events:
        return {role.name for role in knowledge.events[frame].roles}
    if knowledge.knows_action(frame):
        return set(role_kinds(knowledge.action(frame))) - {"robot"}
    ends = {*(s.class_name for s in knowledge.states.values()), *(s.__name__ for s in knowledge.scenarios)}
    return set() if frame in ends else None


MOST_AT_A_SEAT = 10


def check_scenario(knowledge: KnowledgeBase, description: ScenarioDescription, occasion: str) -> list[str]:
    """What is wrong with the description of a set table, as sentences."""
    problems = []
    if description.occasion != occasion:
        problems.append(f"The occasion must be {occasion}.")
    if not re.fullmatch(r"[a-z]+", description.occasion):
        problems.append("The occasion must be one word in lower case.")
    if not 1 <= len(description.setting) <= MOST_AT_A_SEAT:
        problems.append(f"A person needs between 1 and {MOST_AT_A_SEAT} things.")
    positions = [position.where for position in description.setting]
    for where in sorted({w for w in positions if positions.count(w) > 1}):
        problems.append(f"Only one thing can be at the position {where!r}.")
    for name in dict.fromkeys([*(position.kind for position in description.setting), *description.shared]):
        if not CAMEL_CASE.fullmatch(name):
            problems.append(f"{name!r} is not a CamelCase name.")
        elif knowledge.knows(name) and not issubclass(knowledge.kind(name), Item):
            problems.append(f"{name} is nothing that can be put on a table.")
    return problems + check_traits(description.traits, [f.name for f in dataclasses.fields(SetTable)], SetTable)
