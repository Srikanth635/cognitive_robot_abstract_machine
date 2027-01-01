"""
From the words of an input to frames.  A reader keeps to what somebody said.  Here every noun and verb is taken for a
frame that there is, or that somebody can describe, before anybody works out who plays which role.  What the room itself
calls something comes first: if there is a Stove on the map, a stove is that and no Cooktop.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld
from kr_systems.knowledge_systems.frames.frame_classes.actions import Action, Navigating, PickingUp, Placing, Searching
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import NEEDED_FOR
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator, Having
from kr_systems.knowledge_systems.frames.frame_classes.entities import Floor, Furniture, Item, Substance, Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import UnknownActionError
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds
from kr_systems.knowledge_systems.frames.knowledge.wording import Wording, household_words, words_in
from kr_systems.knowledge_systems.frames.reading.requests import Fact, Happened, Part, Request, Unread, Wish

WRITTEN: dict[str, type[Action]] = {a.__name__: a for a in (Navigating, PickingUp, Placing, Searching)}
"""The written actions that a verb can mean.  Their roles are not introduced by words that a description lists."""
CAN_BE_OPEN = NEEDED_FOR["open"]
ON_TOP = ("on", "onto", "in", "into", "over")
"""Where furniture is not put, if that is furniture too."""
WHERETO = ("on", "onto", "in", "into", "to", "at", "over", "under")

def no_thing(name: str) -> str | None:
    """The words in lower case if they cannot be the name of a thing, such as *ready*, or *out dish*."""
    words = [word.lower() for word in words_in(name)]
    return " ".join(words) if set(words) & set(household_words()["no_things"]) else None


@dataclass(kw_only=True)
class Resolver:
    knowledge: KnowledgeBase
    world: BelievedWorld
    wording: Wording = field(init=False)

    def __post_init__(self) -> None:
        self.wording = Wording(knowledge=self.knowledge)

    def resolve(self, part: Part) -> Part:
        match part:
            case Request():
                roles = {role: self._designator(designator) for role, designator in part.roles.items()}
                return self._possible(dataclasses.replace(part, roles=roles, origin=self._name(part.origin)))
            case Unread():
                return self._unread(part)
            case Fact():
                kind, having = self._noun(part.kind)
                value = self._name(part.value) if part.slot == "location" else part.value
                if part.slot in ("location", "present") and self._is(kind, Substance):
                    contained = self._contained(substance=Designator(kind=kind))
                    kind, having = contained.kind, contained.having  # it is there as long as what it is kept in is
                return dataclasses.replace(part, kind=kind, value=value, having=having)
            case Happened():
                nouns = {word: self._noun(noun)[0] for word, noun in part.nouns.items() if word == "" or noun != "Hand"}
                return dataclasses.replace(part, nouns=nouns)
            case Wish() if "table" in part.details:
                return dataclasses.replace(part, details={**part.details, "table": self._name(part.details["table"])})
        return part

    # Words -----------------------------------------------------------------------------

    def _noun(self, word: str) -> tuple[str, Having]:
        if self.world.meant_by(word) or self.world.has(word):
            self.wording.get_to_know(self._sort_of(word))
            return word, ()
        found = self.wording.thing(word)
        if not self.knowledge.knows(found.frame) and (odd := no_thing(word)):
            raise UnknownActionError(f"I do not know what is meant by {odd!r}.")
        self.wording.get_to_know_all(found)
        return found.frame, found.having

    def _name(self, word: str | None) -> str | None:
        return self._noun(word)[0] if word else word

    def _designator(self, designator: Designator) -> Designator:
        kind, having = self._noun(designator.kind)
        return dataclasses.replace(designator, kind=kind, having=(*designator.having, *having))

    def _sort_of(self, name: str) -> str:
        """The frame for what the room calls by that name, or the name itself."""
        return self.world.kinds.get(next(iter(self.world.meant_by(name)), ""), name)

    def _is(self, name: str, kind: type) -> bool:
        if self.world.meant_by(name):
            return kind is Surface
        return self.knowledge.knows(name) and issubclass(self.knowledge.kind(name), kind)

    def _is_unknown(self, name: str) -> bool:
        """Whether nobody knows more of it than its name."""
        return not self.world.meant_by(name) and (not self.knowledge.knows(name) or self.knowledge.is_bare(name))

    # Requests --------------------------------------------------------------------------

    def _unread(self, part: Unread) -> Request | Unread:
        nouns, having, said = {}, {}, part.action
        for word, noun in part.nouns.items():
            nouns[word], having[word] = self._noun(self._behind_door(noun))
        action = self.wording.action(part.action, self._sort_of(nouns[""]))
        action = self._in_place_of(action, said, nouns)
        if action == household_words()["placing"]["beside_a_thing"] and self._is_furniture(nouns[""]):
            action = household_words()["placing"]["furniture"]
        part = dataclasses.replace(part, action=action, nouns=nouns, having={w: h for w, h in having.items() if h})
        if action == Placing.__name__ and not set(WHERETO) & set(nouns):
            if said in household_words()["only_holding"]:
                return self._possible(self._written(dataclasses.replace(part, action=PickingUp.__name__)))
            if part.is_named or said in household_words()["needs_a_place"]:
                raise UnknownActionError(f"Nobody said where to put the {nouns['']} in {part.clause!r}.")
            action = household_words()["placing"]["without_a_place"]
            self.wording.took(part.action, action)
            part = dataclasses.replace(part, action=action)
        if action in WRITTEN and (request := self._written(part)):
            return self._possible(request)
        return self._with_containers(part)

    def _in_place_of(self, action: str, said: str, nouns: dict[str, str]) -> str:
        """
        What the verb means here, going by what else is said and by the sorts of things: what is added to a bathtub is put into
        it, and something put beside another is no simple placing.  The cases are listed in ``words.json``, and hold one after another.
        """
        for case in household_words()["in_place_of"]:
            if case.get("action", action) != action or case.get("said", said) != said:
                continue
            if case.get("is_unknown") and not self._is_unknown(nouns[""]):
                continue
            named = [nouns[word] for word in case.get("words", ("",)) if word in nouns]
            kind = self.knowledge.kind(case["kind"]) if "kind" in case else None
            if any(kind is None or self._is(noun, kind) for noun in named):
                action = case["becomes"]
        return action

    def _written(self, part: Unread) -> Request | None:
        """Such a clause as a request for one of the written actions, if it names all that this takes."""
        action, nouns = WRITTEN[part.action], dict(part.nouns)
        roles = {"target": self._role(part, "")}
        nouns.pop("")
        if "destination" in role_kinds(action):
            if not (word := next((w for w in WHERETO if w in nouns), None)):
                return None
            roles["destination"] = self._role(part, word)
        elsewhere = ("from", "off", *(() if "destination" in roles else ("in", "on", "at", "under")))
        origin = next((nouns[word] for word in elsewhere if word in nouns and self._is(nouns[word], Surface)), None)
        return Request(action=action, roles=roles, origin=origin, whereto=word if "destination" in roles else "")

    @staticmethod
    def _role(part: Unread, word: str) -> Designator:
        return Designator(kind=part.nouns[word], having=part.having.get(word, ()), is_definite=word in part.definite)

    def _possible(self, request: Request) -> Request | Unread:
        """
        What is to be done instead if the action does not go with the things.  Milk is carried in its carton, and what
        goes onto another thing is not simply placed on a surface.
        """
        target, destination = request.roles["target"], request.roles.get("destination")
        is_put_on_top = destination and request.whereto in ON_TOP and self._is_furniture(destination.kind)
        if destination and self._is_furniture(target.kind) and not is_put_on_top:
            return self._to_be_pushed(target, destination, request.whereto or "to", str(request))
        if destination and self._is(destination.kind, Substance) and not self._is(target.kind, Substance):
            destination = self._contained(substance=destination)
        if destination and self._is(destination.kind, Item):
            is_loose = self._is(target.kind, Substance)
            into = self._is(destination.kind, self.knowledge.kind("Vessel"))
            word, placing = "into" if into else "onto", household_words()["placing"]
            return self._with_containers(
                Unread(
                    action=placing["a_substance"] if is_loose and into else placing["onto_a_thing"],
                    nouns={"": target.kind, word: destination.kind}
                    | ({"from": request.origin} if request.origin else {}),
                    clause=str(request),
                    definite=frozenset(w for w, d in (("", target), (word, destination)) if d.is_definite),
                    having={w: d.having for w, d in (("", target), (word, destination)) if d.having},
                )
            )
        if self._is(target.kind, Substance):
            request = dataclasses.replace(request, roles={**request.roles, "target": self._contained(substance=target)})
        return self._through_door(request)

    def _is_furniture(self, name: str) -> bool:
        kind = self._sort_of(name)
        return self.knowledge.knows(kind) and self.knowledge.is_kind_of(kind, Furniture.__name__)

    def _to_be_pushed(self, target: Designator, destination: Designator, word: str, clause: str) -> Unread:
        """Furniture that is to be put somewhere is not picked up, but pushed there."""
        said = (("", target), (word, destination))
        return self._with_containers(
            Unread(
                action=household_words()["placing"]["furniture"],
                nouns={w: d.kind for w, d in said},
                clause=clause,
                definite=frozenset(w for w, d in said if d.is_definite),
                having={w: d.having for w, d in said if d.having},
            )
        )

    def _through_door(self, request: Request) -> Request | Unread:
        """The same as something that takes opening a door first, if there is one in the way."""
        destination, placing = request.roles.get("destination"), household_words()["placing"]
        place, action, word = (
            (destination.kind, placing["behind_a_door"], "into")
            if destination
            else (request.origin, placing["from_behind_a_door"], "from")
        )
        written = self.knowledge.describer.written_actions
        if not place or request.action not in (Placing, PickingUp) or not self._has_door(place):
            return request
        if action not in written and not self.knowledge.knows_action(action):
            return request
        target = request.roles["target"]
        more = {"from": request.origin} if destination and request.origin else {}
        return Unread(
            action=action,
            nouns={"": target.kind, word: place} | more,
            clause=str(request),
            definite=frozenset([*([""] if target.is_definite else []), word]),
            having={"": target.having} if target.having else {},
        )

    def _has_door(self, name: str) -> bool:
        """Whether one has to open something to get at what is in it.  Its frame says so: it can be open or closed."""
        kind = self._sort_of(name)
        self.wording.get_to_know(kind)
        if not self.knowledge.knows(kind) or CAN_BE_OPEN not in self.knowledge.applicable_states(self.knowledge.kind(kind)):
            return False
        behind = (able for able in household_words()["has_door"] if self.knowledge.knows(able))
        return any(self.knowledge.is_kind_of(kind, able) for able in behind)

    def _behind_door(self, noun: str) -> str:
        """Who opens the door of a wardrobe opens the wardrobe."""
        *of, last = words_in(noun)
        whole = "".join(of)
        is_known = of and not self.world.meant_by(noun) and not self.world.has(noun)
        return whole if is_known and last in household_words()["what_is_opened"] and self._has_door(self.wording.thing(whole).frame) else noun

    def _contained(self, *, substance: Designator) -> Designator:
        """What it is in, and if something in this world is named after it, that very thing."""
        having = self.wording.inside(substance=substance.kind, categories=self.world.categories)
        return dataclasses.replace(substance, kind=self._container(substance.kind), having=having)

    def _container(self, substance: str, parent: type[Item] = Item) -> str:
        container = self.wording.container_of(substance, parent)
        self.wording.get_to_know(container)
        self.wording.took(substance, container)
        return container

    def _with_containers(self, part: Unread) -> Unread:
        """The same with something that can be handled wherever the action needs that, and floors for rooms."""
        if not self._can_be_described(part):
            return part
        nouns, having = dict(part.nouns), dict(part.having)
        roles = self.knowledge.ways_to_do(self.knowledge.action(part.action))[:1]
        for action in roles:
            kinds = role_kinds(action)
            for role in action.described_by.roles:
                for word in set(role.prepositions) & set(nouns):
                    noun, kind = nouns[word], kinds[role.name]
                    if issubclass(kind, Item) and self._is(noun, Substance):
                        nouns[word] = self._container(noun, kind)
                        having[word] = self.wording.inside(substance=noun, categories=self.world.categories)
                    elif issubclass(kind, Surface) and noun in household_words()["rooms"]:
                        nouns[word] = Floor.__name__
                        self.wording.took(noun, Floor.__name__)
                    elif issubclass(kind, Surface) and part.action in (messes := household_words()["on_the_floor"]):
                        mess = messes[part.action]  # or null if it can be anything
                        is_a_mess = mess is None or self._is(noun, self.knowledge.kind(mess))
                        if is_a_mess and not self._is(noun, Surface):  # crumbs are swept off the floor
                            nouns[word] = Floor.__name__
                            self.wording.took(noun, Floor.__name__)
        return dataclasses.replace(part, nouns=nouns, having={w: h for w, h in having.items() if h})

    def _can_be_described(self, part: Unread) -> bool:
        """Whether there is a frame for the action, or somebody who can write one."""
        if not self.knowledge.knows_action(part.action):
            describe = self.knowledge.describer.describe_action
            for description in describe(self.knowledge, part.action, None, part.clause):
                self.knowledge.learn_action(description)
        return part.action in self.knowledge.learned_actions
