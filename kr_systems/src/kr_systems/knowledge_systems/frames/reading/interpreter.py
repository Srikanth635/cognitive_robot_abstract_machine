"""
Turns what was read from an instruction into something the robot can work with: an action with
its roles filled, or a scenario to bring about.
"""

from __future__ import annotations

from collections.abc import Container
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld
from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator, Having
from kr_systems.knowledge_systems.frames.frame_classes.entities import Floor, Item, Person, Substance, Surface, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import GaveUp, UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, Status
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario
from kr_systems.knowledge_systems.frames.frame_classes.slots import accepted_kind
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds
from kr_systems.knowledge_systems.frames.knowledge.guessing import unknown_action
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.suitability import suited_for
from kr_systems.knowledge_systems.frames.knowledge.wording import Wording, household_words
from kr_systems.knowledge_systems.frames.reading.requests import Part, Request, Unread, Wish
from kr_systems.knowledge_systems.frames.reading.resolving import WRITTEN

WHERE = {"in", "into", "on", "onto", "over", "to", "at", "under"}
"""Words for where something is or goes."""

MOSTLY = 0.7
"""If what usually plays a role does so less often than this, the rest of the instruction may tell who does."""

USUAL_ROLES = {"with": "tool", "using": "tool", "to": "destination", "into": "destination", "onto": "destination"}
"""What a word usually introduces, in an action that there is no frame for."""


@dataclass(kw_only=True)
class Interpreter:
    knowledge: KnowledgeBase
    world: BelievedWorld
    remarks: list[str] = field(default_factory=list)
    """What was made of an input that says something unusual."""

    def interpret(self, part: Part) -> Request | Scenario:
        match part:
            case Request():
                self._refuse_misfits(part.action, {role: d.kind for role, d in part.roles.items()})
                return self._told_apart(part)
            case Wish():
                return self._scenario(part)
            case Unread():
                return self._told_apart(self._unfamiliar(part))

    def _told_apart(self, request: Request) -> Request:
        """
        In a room that nobody has seen, an unknown word is a place or a thing by what is done with it first, and stays that for
        the rest of the input.
        """
        if not self.world.is_assumed:
            return request
        kinds = role_kinds(request.action)
        for role, designator in request.roles.items():
            name, kind = designator.kind, Surface if issubclass(kinds[role], Surface) else Item
            if not self.world.meant_by(name) and not self.knowledge.knows(name) and issubclass(kinds[role], (Surface, Item)):
                if kind is Item or not Wording(knowledge=self.knowledge).nearest(name, Surface):
                    self.knowledge.kind_or_new(name, kind)
        return request

    def on_map(self, name: str) -> str:
        """The surface meant by a name, so that 'table' finds the only table there is."""
        matches = self.world.meant_by(name)
        if not matches and name == Floor.__name__:
            self.world.add_floor()
            return name
        if len(matches) > 1:
            which = ", ".join(map(self.world.entity_of, matches))
            raise GaveUp(f"There is more than one {name} here, and it is not clear which is meant: {which}.")
        if matches:
            return matches[0]
        Wording(knowledge=self.knowledge).get_to_know(name)
        if self.knowledge.knows(name) and issubclass(self.knowledge.kind(name), Surface):
            self._remark(f"There is no {name} on the map, so its frame holds only what is usual.")
            return name
        if (general := self._more_general(name)) and general != name:
            return self.on_map(general)
        if self.world.is_assumed and self.knowledge.kind_or_new(name, Surface) and self._is_only_a_place(name):
            self._remark(f"I do not know what a {name} is, only that it is a place, so its frame says nothing more.")
            return name
        raise GaveUp(f"There is no {name} here.")

    def _more_general(self, name: str) -> str | None:
        """The place that a name mentions: a TV cabinet is a cabinet."""
        wording = Wording(knowledge=self.knowledge)
        found = wording.nearest(name, Surface)
        if found is None:
            return None
        wording.get_to_know(found.frame)
        self._remark(f"I took the {name} for a {found.frame}.")
        return found.frame

    def _remark(self, remark: str) -> None:
        if remark not in self.remarks:
            self.remarks.append(remark)

    # Scenarios -----------------------------------------------------------------------

    def _scenario(self, wish: Wish) -> Scenario:
        """An instance of the scenario that fits, with defaults for whatever was not said."""
        kind = self.knowledge.scenario(wish.scenario, wish.occasion)
        imagination = Imagination(knowledge=self.knowledge, context=self.world.context)
        details = {}
        for name, value in wish.details.items():
            accepted = accepted_kind(kind, name)
            is_surface = isinstance(accepted, type) and issubclass(accepted, Surface)
            details[name] = imagination.the(self.on_map(value), accepted) if is_surface else value
        return imagination.make(kind, **details)

    def assumptions(self, scenario: Scenario, wish: Wish) -> list[str]:
        """What the instruction left open and a default filled."""
        found = []
        if not wish.occasion:
            found.append(f"I took it to be a {scenario.kind}.")
        for name, belief in scenario.beliefs.items():
            if belief.status is Status.DEFAULT:
                value = getattr(scenario, name)
                shown = value.label if isinstance(value, Surface) else f"{value:g}"
                found.append(f"I assumed {name} = {shown}.")
        return found

    # Actions by name ------------------------------------------------------------------

    def action_named(self, name: str) -> type[Action]:
        """
        :raises UnknownActionError: if there is no such frame, or if it only says what several actions have in common.
        """
        action = WRITTEN.get(name) or self._action(Unread(action=name, nouns={}, clause=name))
        if action is None or (issubclass(action, GeneratedAction) and action.is_general):
            raise UnknownActionError(f"There is no frame for an action called {name}, or only a general one.")
        return action

    # Unfamiliar verbs ----------------------------------------------------------------

    def _unfamiliar(self, part: Unread) -> Request:
        """
        Find or generate the action for an unfamiliar verb, and who plays which role in it.  An
        action known only in general is done in the first way that suits what was said.
        """
        problems = []
        if (known := self._action(part)) is None:
            if self.knowledge.is_bare(part.nouns[""]) or not self._is_something(part.nouns[""]):
                raise UnknownActionError(f"I know neither what {part.action} is, nor what {part.nouns['']} is.")
            return self._assign_roles(self._made_up(part), part)
        for action in self.knowledge.ways_to_do(known):
            try:
                return self._assign_roles(action, part)
            except UnknownActionError as problem:
                problems.append(problem)
        if len(problems) == 1 and not self.knowledge.action(part.action).is_general:
            raise problems[0]
        reasons = " ".join(map(str, problems))
        raise UnknownActionError(
            f"I know {part.action} only in general, and no way to do it that suits this. {reasons}".strip()
        )

    def _assign_roles(self, action: type[GeneratedAction], part: Unread) -> Request:
        described = action.described_by
        roles: dict[str, str] = {}
        definite = {role.name for role in described.roles if part.definite & set(role.prepositions)}
        having: dict[str, Having] = {}
        origin = None
        for word, noun in part.nouns.items():
            if role := self._role_for(word, noun, action, roles):
                roles[role], having[role] = noun, part.having.get(word, ())
            elif word == "from" and self._is_surface(noun):
                origin = noun
            elif word:
                self._remark(f"I left out {word!r} {noun}, since {action.__name__} has no role for that.")
            else:
                raise UnknownActionError(f"I do not know what {noun} means for {action.__name__}.")
        self._refuse_misfits(action, roles)
        self._refuse_misreadings(action, roles)
        self._wonder(action, roles)
        self._say_what_is_unknown(action, roles)
        given = dict(roles)
        kept_in = next((roles[r.name] for r in described.roles if self._is_loose(roles.get(r.name))), None)
        for role in described.roles:
            if role.name in roles or role.part_of or (role.typical is not None and role.confidence > MOSTLY):
                continue
            is_needed = role.typical is None
            filler = self.knowledge.usual_filler(action, role.name, given, part.clause, is_needed)
            if filler is None and is_needed and kept_in and role_kinds(action)[role.name] is Vessel:
                wording = Wording(knowledge=self.knowledge)
                filler = wording.container_of(kept_in, Vessel)
                having[role.name] = wording.inside(substance=kept_in, categories=self.world.categories)
                self._remark(f"I took the {role.name} to be a {filler}, since that is what {kept_in} is kept in.")
            if filler is None and is_needed:
                raise UnknownActionError(f"{action.__name__} needs a {role.name}, and the instruction names none.")
            if filler and (is_needed or self._would_do(filler, action, role.name)):
                roles[role.name] = filler
        kinds = role_kinds(action)
        named = ["target", *having]  # rather the target than anything else that was named
        comes = next((role for role in named if role in roles and issubclass(kinds[role], Item)), None)
        return Request(
            action=action,
            origin=origin if comes else None,
            origin_of=comes or "target",
            roles={
                role: Designator(
                    kind=noun,
                    having=having.get(role, ()),
                    is_definite=role in definite,
                    tag="another" if role not in given and noun in given.values() else "",
                )
                for role, noun in roles.items()
            },
        )

    def _role_for(self, word: str, noun: str, action: type[GeneratedAction], taken: Container[str]) -> str | None:
        """
        The role that a word introduces.  Where things go is said in many ways, so if none has exactly that word, one with
        a similar word does, as long as the thing can play it.
        """
        kinds = role_kinds(action)
        free = [role for role in action.described_by.roles if role.name not in taken]
        exact = [role.name for role in free if word in role.prepositions]
        similar = [role.name for role in free if word in WHERE and WHERE & set(role.prepositions)]

        def suits(role: str) -> bool:
            return self._is_surface(noun) if issubclass(kinds[role], Surface) else self._could_be(noun, kinds[role])

        return next((role for role in [*exact, *similar] if suits(role)), exact[0] if exact else None)

    def _is_loose(self, name: str | None) -> bool:
        return name is not None and self.knowledge.is_kind_of(name, Substance.__name__)

    def _is_something(self, name: str) -> bool:
        return bool(self.world.meant_by(name)) or self.knowledge.knows(name)

    def _is_surface(self, name: str) -> bool:
        return bool(self.world.meant_by(name)) or self.knowledge.is_kind_of(name, Surface.__name__)

    def _refuse_misfits(self, action: type[Action], roles: dict[str, str]) -> None:
        """
        :raises UnknownActionError: if something cannot play its role, such as a sink that is to be picked up.
        """
        kinds = role_kinds(action)
        for role, noun in roles.items():
            if not issubclass(kinds[role], Surface) and not self._could_be(noun, kinds[role]):
                raise UnknownActionError(
                    f"The {role} of {action.__name__} has to be a {kinds[role].__name__}, unlike {noun}."
                )

    def _refuse_misreadings(self, action: type[Action], roles: dict[str, str]) -> None:
        """
        :raises UnknownActionError: if the verb hardly means this action when it is said of such a thing: glasses that
            are put on are none to drink from.
        """
        suited = suited_for(self.knowledge, action).get("target")
        noun = roles.get("target", "")
        if noun in household_words()["rooms"] and not issubclass(role_kinds(action)["target"], Surface):
            raise UnknownActionError(f"I do not know what {action.__name__} means for a whole {noun}.")
        if action.__name__ in household_words()["only_of"] and suited and self.knowledge.knows(noun):
            if suited.rules_out(self.knowledge, noun):
                raise UnknownActionError(f"I do not know what {action.__name__} means for a {noun}.")

    def _would_do(self, noun: str, action: type[Action], role: str) -> bool:
        """Whether what somebody proposed can play a role, and is not known to be something else than people use for it."""
        if not self._could_be(noun, role_kinds(action)[role]):
            return False
        suited = suited_for(self.knowledge, action).get(role)
        return suited is None or not self.knowledge.knows(noun) or not suited.rules_out(self.knowledge, noun)

    def _wonder(self, action: type[Action], roles: dict[str, str]) -> None:
        """What somebody asked for is done with what they said, even if nobody else would take that for it."""
        for role, suited in suited_for(self.knowledge, action).items():
            if self.knowledge.knows(noun := roles.get(role, "")) and suited.rules_out(self.knowledge, noun):
                self._remark(f"{noun} as the {role} of {action.__name__} is unusual, since that is usually {suited}.")

    def _say_what_is_unknown(self, action: type[GeneratedAction], roles: dict[str, str]) -> None:
        """What is usual for an action is usual for what people do it to, and nobody knows whether this is one of those."""
        target = roles.get("target", "")
        is_known = not target or self.world.meant_by(target) or self.world.has(target)
        if is_known or (self.knowledge.knows(target) and not self.knowledge.is_bare(target)):
            return
        if supposed := [r.name for r in action.described_by.roles if r.typical is not None and r.name not in roles]:
            self._remark(
                f"I do not know what a {target} is, so the usual {' and '.join(supposed)} of {action.__name__} may not suit it."
            )

    def _action(self, part: Unread) -> type[Action] | None:
        """The frame for the verb, or None if there is none and nobody could write one."""
        if not self.knowledge.knows_action(part.action):
            for description in self.knowledge.describer.describe_action(self.knowledge, part.action, None, part.clause):
                self.knowledge.learn_action(description)
        # The written auxiliaries are known as well, but nobody asks for them.
        return self.knowledge.action(part.action) if part.action in self.knowledge.learned_actions else None

    def _made_up(self, part: Unread) -> type[GeneratedAction]:
        """
        A frame with no more in it than what was said and what holds for nearly everything that is done to a thing.  It is
        not kept, so that somebody can describe the action properly later.
        """
        roles = {word: "target" if not word else USUAL_ROLES.get(word, f"{word}_what") for word in part.nouns}
        description = unknown_action(
            part.action,
            {role: (word, self._sort_of_thing(part.nouns[word])) for word, role in roles.items() if word != "from"},
        )
        self._remark(
            f"I have no frame for {part.action}, so its frame says only who takes part. Ask somebody about it."
        )
        return description.make_class(self.knowledge.kind)

    def _sort_of_thing(self, name: str) -> str:
        """The most general family of something, which is an item unless there is more to be known."""
        if self._is_surface(name):
            return Surface.__name__
        families = (Item, Substance, Person)
        return next((f.__name__ for f in families if self.knowledge.is_kind_of(name, f.__name__)), Item.__name__)

    def _is_only_a_place(self, name: str) -> bool:
        """Whether an unknown word was already taken for a place."""
        return self.world.is_assumed and issubclass(self.knowledge.kind(name), Surface)

    def _could_be(self, name: str, kind: type[Frame]) -> bool:
        """Whether nothing speaks against a thing being of a kind.  Unknown things may be anything."""
        if self.world.meant_by(name):
            return False
        return (
            not self.knowledge.knows(name)
            or (self.knowledge.is_bare(name) and not self._is_only_a_place(name))
            or issubclass(self.knowledge.kind(name), kind)
        )
