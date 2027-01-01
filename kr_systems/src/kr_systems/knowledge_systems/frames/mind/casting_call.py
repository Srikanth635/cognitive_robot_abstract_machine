"""
Fills the open roles of an action that somebody asked for in the terms of the frames and not in words.  What is usual says
which of the things in view would do: milk is poured from its carton, and a table is wiped with a sponge.  What the
frames cannot decide stays undecided, and all candidates are given back with what speaks for them and against them.
"""

from __future__ import annotations

import contextlib
import enum
import re
import typing
from dataclasses import dataclass, field, replace

from kr_systems.knowledge_systems.frames.boundary.inputs import ActionInput, Filler
from kr_systems.knowledge_systems.frames.boundary.representation import Candidate, RoleChoice
from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator, Having
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Substance, Surface, Vessel
from kr_systems.knowledge_systems.frames.frame_classes.naming import class_name
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError, DescriberError, UnknownActionError
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Verdict
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.suitability import suited_for
from kr_systems.knowledge_systems.frames.knowledge.topics import Topic
from kr_systems.knowledge_systems.frames.knowledge.wording import CONFIDENCE, STANDS_FOR
from kr_systems.knowledge_systems.frames.reading.requests import Request
from kr_systems.knowledge_systems.frames.mind.casting import cast
from kr_systems.knowledge_systems.frames.mind.grounding import Certainty, Grounding
from kr_systems.knowledge_systems.frames.mind.storage import Storage

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


CLEANS = "cleaning"
"""The purpose of what nothing to eat or drink comes from."""


class Fit(enum.IntEnum):
    """How well something suits a role.  The best comes first."""

    USUAL = 0
    INSTEAD = 1
    """It is not usual, but the next best if nothing usual is there."""
    POSSIBLE = 2
    UNLIKELY = 3


@dataclass(frozen=True, kw_only=True)
class Usual:
    """What plays a role as a rule."""

    kinds: dict[str, float] = field(default_factory=dict)
    """With how often they do."""
    reason: str = ""
    fit: Fit = Fit.USUAL
    """What that makes of a candidate."""
    purposes: tuple[str, ...] = ()
    """What it has to be good for, if that tells more than any kinds: milk is there to be drunk, and so is what comes from a mug."""

    @property
    def confidence(self) -> float:
        return max(self.kinds.values(), default=CONFIDENCE[STANDS_FOR] if self.purposes else 0.0)


@dataclass(kw_only=True)
class CastingCall:
    mind: Mind

    def request(self, given: ActionInput) -> Request:
        """
        The action with everything in its roles that is settled or usual.

        :raises UnknownActionError: if there is no such frame, or if nothing tells who should play a role.
        :raises ContractError: if it names a role or an entity that there is not.
        """
        self.mind.perception.look()
        action = self.mind.interpreter.action_named(given.action)
        kinds = {role: kind for role, kind in role_kinds(action).items() if role != "robot"}
        if unknown := {*given.roles, *given.candidates} - set(kinds):
            raise ContractError(f"{given.action} has no role called {', '.join(sorted(unknown))}.")
        call = Audition(mind=self.mind, action=action, kinds=kinds, text=given.text)
        for role, filler in given.roles.items():
            call.settle(role, filler)
        # A substance comes last, since what it is in tells which one it is.
        for role in sorted(set(kinds) - set(given.roles), key=lambda role: (issubclass(kinds[role], Substance), role)):
            call.fill(role, given.candidates.get(role))
        return call.request()


@dataclass(kw_only=True)
class Audition:
    """One action, and who has a role in it so far."""

    mind: Mind
    action: type[Action]
    kinds: dict[str, type[Frame]]
    text: str
    roles: dict[str, Designator] = field(default_factory=dict)
    supposed: dict[str, float] = field(default_factory=dict)
    undecided: list[str] = field(default_factory=list)
    _other_places: dict[str, dict[str, float]] = field(default_factory=dict)
    """Where a thing is kept as well, once somebody was asked."""

    def request(self) -> Request:
        if self.undecided:
            missing = " and ".join(f"which {self.kinds[role].__name__} is the {role}" for role in self.undecided)
            raise UnknownActionError(f"Nothing tells {missing}.")
        return Request(action=self.action, roles=self.roles, supposed=self.supposed)

    # What was said ---------------------------------------------------------------------

    def settle(self, role: str, filler: Filler) -> None:
        """
        :raises ContractError: if there is no such entity, or if it says neither an entity nor a kind.
        :raises UnknownActionError: if that cannot play the role.
        """
        if filler.entity is None and filler.kind is None:
            raise ContractError(f"Say which entity or what kind of thing the {role} is.")
        kind = filler.kind if filler.entity is None else self._kind_of(filler.entity)
        if kind is None:
            raise ContractError(f"There is no {filler.entity} in the believed world.")
        wording = self.mind.resolver.wording
        wording.get_to_know(kind)
        having: Having = ()
        if filler.entity is None and not issubclass(self.kinds[role], Substance) and wording.substance(category=kind):
            having = wording.inside(substance=kind, categories=self.mind.world.categories)
            kind = wording.container_of(kind, self.kinds[role])
        if not self._can_play(kind, role, filler.entity):
            raise UnknownActionError(
                f"The {role} of {self.action.__name__} has to be a {self.kinds[role].__name__}, unlike {filler}."
            )
        if why := self._why_unsuited(role, kind):
            self.mind.report.excuses.append(f"I took {filler} for the {role} as I was told, although {why[0]}.")
        self._cast(role, kind, filler.entity, having=having)

    def _kind_of(self, entity: str) -> str | None:
        """What an entity of the believed world is.  A surface goes by a name of its own, which is a kind as well."""
        if (name := self.mind.world.name_of(entity)) in self.mind.world.surfaces:
            return name
        thing = self.mind.scene.things.get(entity)
        return thing.kind if thing else None

    def _can_play(self, kind: str, role: str, entity: str | None = None) -> bool:
        """A box is no vessel, but one that is known to have cereal in it does for one."""
        if self.kinds[role] is Vessel and entity and self.mind.grounder.contents(name=entity):
            return True
        return self.mind.knowledge.knows(kind) and issubclass(self.mind.knowledge.kind(kind), self.kinds[role])

    def _cast(
        self, role: str, kind: str, entity: str | None, grounding: Grounding | None = None, having: Having = ()
    ) -> None:
        is_surface = issubclass(self.kinds[role], Surface)
        is_namesake = any(other.kind == kind for other in self.roles.values())
        designator = Designator(kind=kind, tag=role if is_namesake and not is_surface else "", is_fixed=is_surface, having=having)
        self.roles[role] = designator
        if entity and not is_surface:
            self.mind.grounder.pin(designator, entity)
            if grounding:
                self.mind.grounder.groundings[designator] = grounding
        elif grounding and grounding.certainty is Certainty.OPEN:
            self.mind.grounder.places[kind] = grounding

    # What was left open ----------------------------------------------------------------

    def fill(self, role: str, entities: tuple[str, ...] | None) -> None:
        """
        Say who could play an open role, the most usual first.  Between those that are equally usual nothing is chosen.

        :param entities: those to choose from, or None for all that are in view.
        """
        if issubclass(self.kinds[role], Substance):
            self._fill_with_contents(role)
            return
        usual = self._by_purpose(role, entities) or self._usual(role)
        candidates, meant = self._judged(role, usual, entities), usual
        if usual.kinds and not any(fit is Fit.USUAL for fit, _ in candidates):
            for other in self._instead(role, usual):
                judged = self._judged(role, other, entities)
                if any(fit is Fit.INSTEAD for fit, _ in judged):
                    candidates, meant = judged, other
                    break
        if entities is None and (usual.kinds or usual.purposes):  # nobody asked whether a table could be wiped with a mug as well
            candidates = [found for found in candidates if found[0] is meant.fit]
        suited = [found for found in candidates if found[0] is not Fit.UNLIKELY]
        best = [candidate for fit, candidate in suited if fit is meant.fit]
        best = [candidate for candidate in best if self._is_in_hand(candidate.entity)] or best
        filled = best[0] if best else suited[0][1] if len(suited) == 1 else None
        others = [c.entity for c in best if c is not filled and not self._is_part_of(c, filled)]
        equals = self._wholes([c for c in best if c.rank == filled.rank])
        equals = equals if len(equals) > 1 else ()
        is_settled = meant is usual and (not others if best else len(suited) == 1)
        confidence = usual.confidence
        self.mind.report.choices.append(
            RoleChoice(
                role=role,
                usual=tuple(usual.kinds),
                confidence=confidence,
                chosen=filled.entity if filled and not equals else None,
                equally_usual=equals,
                is_settled=is_settled,
                candidates=tuple(candidate for _, candidate in candidates),
            )
        )
        if filled:
            sure = confidence if meant is usual else max(meant.kinds.values())
            self._fill_with(role, filled, others, sure, is_open=bool(equals))
        elif usual.kinds:
            known = (name for name in usual.kinds if self._can_play(name, role))
            self._cast(role, next(known, self.kinds[role].__name__), None)
            self.supposed[role] = confidence
        else:
            self.undecided.append(role)

    def _judged(self, role: str, usual: Usual, entities: tuple[str, ...] | None) -> list[tuple[Fit, Candidate]]:
        """All candidates, the best first.  What nobody can describe, such as a tub, is not looked for."""
        for name in usual.kinds:
            self.mind.resolver.wording.get_to_know(name)
        known = {name: sure for name, sure in usual.kinds.items() if self.mind.knowledge.knows(name)}
        usual = replace(usual, kinds=known)
        storage, found = self._storage(role, usual), list(self._candidates(role, usual, entities))
        if storage:
            found.sort(key=lambda one: (one[0], storage.order(one[1].entity)))
        judged = [((fit, self._distance(role, candidate.entity, usual)), candidate) for fit, candidate in found]
        ranks = {how_good: rank for rank, how_good in enumerate(sorted({how_good for how_good, _ in judged}))}
        ranked = [(how_good[0], replace(candidate, rank=ranks[how_good])) for how_good, candidate in judged]
        return sorted(ranked, key=lambda one: one[1].rank)

    def _fill_with(
        self, role: str, chosen: Candidate, others: list[str], confidence: float, is_open: bool = False
    ) -> None:
        """
        :param is_open: whether others are just as usual.  The frame needs something in it, but nobody has chosen then.
        """
        because = "; ".join(chosen.because) or "nothing else is left"
        as_well = "others are just as usual" if is_open else "but others would do as well"
        reason = f"{because}, {as_well}" if others else because
        certainty = Certainty.OPEN if is_open else Certainty.CHOSEN
        grounding = Grounding(entity=chosen.entity, certainty=certainty, reason=reason, others=tuple(others))
        self._cast(role, self._kind_of(chosen.entity), chosen.entity, grounding)
        self.supposed[role] = (confidence or CONFIDENCE[STANDS_FOR]) / (1 + len(others))

    def _fill_with_contents(self, role: str) -> None:
        """What is poured is what the source usually holds."""
        holder = next((r for r in self.roles if self._has_to_hold_something(r)), None)
        contents = None
        if holder:
            source = self.roles[holder]
            contents = next(iter(self._contents_in(self.mind.grounder.grounding(source).entity, source.kind)), None)
        self._cast(role, contents or Substance.__name__, None)
        self.supposed[role] = CONFIDENCE[STANDS_FOR] * self.supposed.get(holder, 1.0) if contents else 0.0
        self.mind.report.choices.append(
            RoleChoice(role=role, usual=(contents,) if contents else (), confidence=self.supposed[role])
        )

    # What is usual ---------------------------------------------------------------------

    def _usual(self, role: str) -> Usual:
        """What usually plays a role, given who plays the others.  A language model is asked if there is one."""
        if issubclass(self.action, GeneratedAction):
            described = next(r for r in self.action.described_by.roles if r.name == role)
            if described.typical:
                reason = f"that is the usual {role} for {self.action.__name__}"
                return Usual(kinds={described.typical: described.confidence}, reason=reason)
        substance = next((d.kind for r, d in self.roles.items() if issubclass(self.kinds[r], Substance)), None)
        if substance and self._has_to_hold_something(role):
            return Usual(
                kinds={self._container_of(substance, role): CONFIDENCE[STANDS_FOR]},
                reason=f"{substance} is usually kept in one",
            )
        target = self.roles.get("target")
        if target and issubclass(self.kinds[role], Surface) and issubclass(self.kinds["target"], Item):
            slot = self._usual_place(target)
            places = {slot.typical: slot.confidence} if slot.typical else {}
            return Usual(kinds=places | dict(slot.alternatives), reason=f"a {self._what_is_kept(designator=target)} is usually kept there")
        given = {role: designator.kind for role, designator in self.roles.items()}
        named = self.mind.knowledge.usual_filler(self.action, role, given, self.text)
        return Usual(kinds={named: CONFIDENCE[STANDS_FOR]}, reason="somebody was asked") if named else Usual()

    def _by_purpose(self, role: str, entities: tuple[str, ...] | None) -> Usual | None:
        """
        What a substance is poured into, if something is there that is good for the same: milk is for drinking, so a mug
        is what is usual, and neither a vase nor a soap bottle.  None if that tells nothing.
        """
        if not issubclass(self.kinds[role], Vessel) or self._has_to_hold_something(role):
            return None
        substances = [self._purposes(kind) for kind in self._poured()]
        purposes = tuple(dict.fromkeys(purpose for each in substances for purpose in each))
        there = (self._kind_of(entity) for entity in (self._in_view(role) if entities is None else entities))
        if not any(set(purposes) & {*self._purposes(kind)} for kind in there if kind):
            return None
        return Usual(reason=f"both are for {' and '.join(purposes)}", purposes=purposes)

    def _poured(self) -> tuple[str, ...]:
        """The substance that the action is about, or else what is usually in what it comes from."""
        said = tuple(d.kind for role, d in self.roles.items() if issubclass(self.kinds[role], Substance))
        holders = [self.roles[role] for role in self.roles if self._has_to_hold_something(role)]
        held = (self._contents_in(self.mind.grounder.grounding(each).entity, each.kind) for each in holders)
        return said or tuple(substance for contents in held for substance in contents)

    def _purposes(self, kind: str) -> tuple[str, ...]:
        knowledge = self.mind.knowledge
        self.mind.resolver.wording.get_to_know(kind)
        return knowledge.purposes(knowledge.kind(kind)) if knowledge.knows(kind) else ()

    def _instead(self, role: str, usual: Usual) -> typing.Iterator[Usual]:
        """What comes next if nothing usual is there: what is known of this very case first, and then what is similar."""
        missing = " or ".join(usual.kinds)
        reason = f"there is no {missing}"
        target = self.roles.get("target")
        is_place = issubclass(self.kinds[role], Surface)
        if is_place and target and issubclass(self.kinds["target"], Item):
            if places := self._second_best(self._what_is_kept(designator=target), usual):
                yield Usual(kinds=places, reason=reason, fit=Fit.INSTEAD)
        if similar := self._more_general(role, usual):
            yield Usual(kinds=similar, reason=reason, fit=Fit.INSTEAD)
        if self._has_to_hold_something(role) and (vessels := self._other_vessels(usual)):
            yield Usual(kinds=vessels, reason=reason, fit=Fit.INSTEAD)

    def _second_best(self, kind: str, usual: Usual) -> dict[str, float]:
        """Asked once for each thing, when only the usual places are looked for."""
        if kind not in self._other_places:
            self._other_places[kind] = dict(self.mind.knowledge.adviser.other_places(kind, tuple(usual.kinds)))
        return self._other_places[kind]

    def _storage(self, role: str, usual: Usual) -> Storage | None:
        """What tells one drawer from another, if the role is the place where something is kept."""
        target = self.roles.get("target")
        if not (usual.kinds and target and issubclass(self.kinds[role], Surface)):
            return None
        if not issubclass(self.kinds["target"], Item):
            return None
        others = self._second_best(self._what_is_kept(designator=target), usual)
        known = others | {name: max(sure, others.get(name, 0.0)) for name, sure in usual.kinds.items()}
        return Storage(mind=self.mind, usual=usual.kinds, known=known)

    def _container_of(self, substance: str, role: str) -> str:
        """What a substance is usually in, by its own name if there is no frame for that, such as a bag."""
        container = self.mind.resolver.wording.container_of(substance, self.kinds[role])
        kept_in = self.mind.knowledge.slots(self.mind.knowledge.kind(substance))["kept_in"].typical
        return class_name(kept_in) if kept_in and container == Vessel.__name__ else container

    def _other_vessels(self, usual: Usual) -> dict[str, float]:
        """What else the substance is kept in or poured from, the most usual first."""
        substance = next((d.kind for r, d in self.roles.items() if issubclass(self.kinds[r], Substance)), None)
        if substance is None:
            return {}
        knowledge = self.mind.knowledge
        found = dict(knowledge.adviser.other_vessels(substance, tuple(usual.kinds)))
        for vessel, sure in knowledge.slots(knowledge.kind(substance))["kept_in"].alternatives:
            found[class_name(vessel)] = max(sure, found.get(class_name(vessel), 0.0))
        if CLEANS not in knowledge.purposes(knowledge.kind(substance)):
            found = {vessel: sure for vessel, sure in found.items() if not self._is_for_cleaning(vessel)}
        return dict(sorted(found.items(), key=lambda vessel: -vessel[1]))

    def _is_for_cleaning(self, vessel: str) -> bool:
        """Vinegar may be in a spray bottle, but nobody pours that over a salad."""
        return CLEANS in self._purposes(vessel)

    def _more_general(self, role: str, usual: Usual) -> dict[str, float]:
        """
        The families of what is usual: any jar for a jam jar, and any cabinet for a pantry.  Nothing takes the place of
        a place that is special, since a cabinet does not cool as a fridge does.
        """
        is_place = issubclass(self.kinds[role], Surface)
        storage = Storage(mind=self.mind, usual=usual.kinds, known=usual.kinds)
        knowledge, found = self.mind.knowledge, {}
        for name, sure in usual.kinds.items():
            if not knowledge.knows(name):
                continue
            for general in knowledge.kind(name).lineage()[1:]:
                if general in (self.kinds[role], Vessel, Surface, Item):
                    break
                if is_place and storage.is_special(name, general.__name__):
                    break
                found.setdefault(general.__name__, sure * CONFIDENCE[STANDS_FOR])
        return found

    def _what_is_kept(self, *, designator: Designator) -> str:
        """
        What tells where something is kept: with a box of cereal it is the cereal and not the box, but a milk carton is
        a frame of its own.
        """
        entity = self.mind.grounder.grounding(designator).entity
        inside = self.mind.grounder.contents(name=entity) if entity else None
        return inside if inside and not self._contents_of(designator.kind) else designator.kind

    def _usual_place(self, designator: Designator) -> Slot:
        """Where such things are kept.  Whoever knows more than the frame is asked once if it does not say."""
        knowledge, kind, kept = self.mind.knowledge, designator.kind, self._what_is_kept(designator=designator)
        if kept != kind and (said := knowledge.describer.place_of_contents(knowledge, kept)):
            return said.in_slot(knowledge.slots(knowledge.kind(kind), self.mind.world.context)["location"])
        slot = knowledge.slots(knowledge.kind(kind), self.mind.world.context)["location"]
        if knowledge.lacks(kind, "location") and Topic.BUILD.value not in knowledge.told.get(kind, ()):
            with contextlib.suppress(DescriberError):  # then it stays open
                knowledge.fill(kind, Topic.BUILD)
            slot = knowledge.slots(knowledge.kind(kind), self.mind.world.context)["location"]
        return slot

    def _has_to_hold_something(self, role: str) -> bool:
        """Whether the frame before the action says that this is not empty, as with what is poured from."""
        return self._has(role, "empty", "False")

    def _has(self, role: str, slot: str, value: str) -> bool:
        """What the frame before the action says of who plays a role."""
        before = self.mind.knowledge.transition(self.action).before
        return any(aspect.slot == f"{role}.{slot}" and aspect.holds == value for aspect in before.aspects)

    def _is_in_hand(self, entity: str) -> bool:
        return self.mind.world.held is not None and self.mind.world.held.name == entity

    def _contents_in(self, entity: str | None, kind: str) -> tuple[str, ...]:
        """
        What is usually in this very thing, which the camera may call a MustardBottle if its frame is that of any, or
        what it was named after.
        """
        if entity and (inside := self.mind.grounder.contents(name=entity)):
            return (inside,)
        return self._contents_of(kind) or self._contents_of((entity and self.mind.world.called(entity)) or "")

    def _contents_of(self, kind: str) -> tuple[str, ...]:
        """What is usually in such a thing, going by its name: milk in a MilkCarton, salt and pepper in a shaker."""
        words, found = re.findall(r"[A-Z][a-z0-9]*", kind), []
        while name := self._first_substance(words):
            found.append(name)
            words = words[len(re.findall(r"[A-Z][a-z0-9]*", name)) :]
        return tuple(found)

    def _first_substance(self, words: list[str]) -> str | None:
        """What a name begins with, if that is a substance and more comes after it."""
        for end in range(len(words) - 1, 0, -1):
            name = "".join(words[:end])
            self.mind.resolver.wording.get_to_know(name)
            if self.mind.knowledge.knows(name) and self.mind.knowledge.is_kind_of(name, Substance.__name__):
                return name
        return None

    # The candidates --------------------------------------------------------------------

    def _candidates(
        self, role: str, usual: Usual, entities: tuple[str, ...] | None
    ) -> typing.Iterator[tuple[Fit, Candidate]]:
        for entity in dict.fromkeys(self._in_view(role) if entities is None else entities):
            kind = self._kind_of(entity)
            if kind is None:
                raise ContractError(f"There is no {entity} in the believed world.")
            if self._can_play(kind, role, entity):
                fit, because = self._fit(role, kind, entity, usual)
                kind = self.mind.world.kinds.get(kind, kind)
                yield (fit, Candidate(entity=entity, kind=kind, fit=fit.name.lower(), because=because))
            elif entities is not None:
                needed = self.kinds[role].__name__
                self.mind.report.excuses.append(f"{entity} cannot be the {role}, since that has to be a {needed}.")

    def _in_view(self, role: str) -> list[str]:
        if issubclass(self.kinds[role], Surface):
            return [self.mind.world.entity_of(name) for name in self.mind.world.surfaces]
        return list(self.mind.scene.things)

    def _fit(self, role: str, kind: str, entity: str, usual: Usual) -> tuple[Fit, tuple[str, ...]]:
        grounder = self.mind.grounder
        if (other := next((r for r, d in self.roles.items() if self._is_cast(d, entity, kind)), None)) is not None:
            return Fit.UNLIKELY, (f"it is the {other} already",)
        with grounder.trying_out():
            if objections := self._objections(role, kind, entity):
                return Fit.UNLIKELY, objections
        if not usual.kinds and self._is_in_hand(entity) and self._has(role, "held", "True"):
            return Fit.USUAL, ("it is in the hand",)
        is_usual = usual.fit is Fit.USUAL and any(self.mind.knowledge.is_kind_of(kind, name) for name in usual.kinds)
        if not is_usual and (why := self._why_unsuited(role, kind)):
            return Fit.UNLIKELY, why
        if usual.purposes:
            return self._fit_by_purpose(kind, usual)
        contents = self._contents_in(entity, kind) if self._has_to_hold_something(role) else ()
        holds = f"it usually holds {' or '.join(contents)}"
        if contents and not any(self._is_wanted(substance) for substance in contents):
            return Fit.UNLIKELY, (holds,)
        if storage := self._storage(role, usual):
            if not storage.suits(entity):
                return Fit.POSSIBLE, storage.why_not(entity)
            built_in = storage.built_in(entity)
            return usual.fit, (usual.reason, *([f"it has a {' and a '.join(built_in)}"] if built_in else []))
        if family := [name for name in usual.kinds if self.mind.knowledge.is_kind_of(kind, name)]:
            if not contents and (other := self._other_purposes(kind, family)):
                return Fit.POSSIBLE, (f"it is for {' and '.join(other)}",)
            return usual.fit, (usual.reason,)
        if contents:
            return Fit.USUAL, (holds,)
        return Fit.POSSIBLE, ()

    def _fit_by_purpose(self, kind: str, usual: Usual) -> tuple[Fit, tuple[str, ...]]:
        """Nobody drinks from what is there for cleaning.  Of anything else, such as a bowl, it is only not usual."""
        own = self._purposes(kind)
        if set(own) & {*usual.purposes}:
            return usual.fit, (usual.reason,)
        because = (f"it is for {' and '.join(own)}",) if own else ()
        return (Fit.UNLIKELY if (CLEANS in own) != (CLEANS in usual.purposes) and own else Fit.POSSIBLE), because

    def _why_unsuited(self, role: str, kind: str) -> tuple[str, ...]:
        """Why nobody would take such a thing for that, although it could play the role."""
        suited = suited_for(self.mind.knowledge, self.action).get(role)
        if suited is None or not suited.rules_out(self.mind.knowledge, kind):
            return ()
        return (f"the {role} of {self.action.__name__} is usually {suited}",)

    def _is_wanted(self, contents: str) -> bool:
        """Whether that is what the action is about, or a sort of it, or if nobody said what it is about."""
        is_kind_of = self.mind.knowledge.is_kind_of
        substances = [d.kind for role, d in self.roles.items() if issubclass(self.kinds[role], Substance)]
        return not substances or any(is_kind_of(contents, s) or is_kind_of(s, contents) for s in substances)

    def _other_purposes(self, kind: str, family: list[str]) -> list[str]:
        """What it is good for and its family is not: a spray bottle is for cleaning, and wine does not come from it."""
        purposes = self.mind.knowledge.purposes
        shared = {purpose for name in family for purpose in purposes(self.mind.knowledge.kind(name))}
        return [purpose for purpose in purposes(self.mind.knowledge.kind(kind)) if purpose not in shared]

    def _wholes(self, candidates: list[Candidate]) -> tuple[str, ...]:
        """Without those that are only a part of another one, such as a shelf in a fridge."""
        return tuple(c.entity for c in candidates if not any(self._is_part_of(c, w) for w in candidates if w is not c))

    def _is_part_of(self, candidate: Candidate, chosen: Candidate | None) -> bool:
        """The drawer of the fridge is no other place than the fridge."""
        return chosen is not None and self.mind.world.is_part_of(candidate.entity, chosen.entity)

    def _distance(self, role: str, entity: str, usual: Usual) -> tuple[float, ...]:
        """How far something is from what is usual, the most usual first."""
        if storage := self._storage(role, usual):
            return storage.how_usual(entity)
        kind, is_kind_of = self._kind_of(entity), self.mind.knowledge.is_kind_of
        return (next((rank for rank, name in enumerate(usual.kinds) if is_kind_of(kind, name)), len(usual.kinds)),)

    def _is_cast(self, designator: Designator, entity: str, kind: str) -> bool:
        return self.mind.grounder.grounding(designator).entity == entity or (
            designator.is_fixed and designator.kind == kind
        )

    def _objections(self, role: str, kind: str, entity: str) -> tuple[str, ...]:
        """What the action expects of this role, is not so for this candidate, and cannot be mended."""
        before = dict(self.roles)
        self._cast(role, kind, entity)
        others = {
            r: Designator(kind=self.kinds[r].__name__, tag="not chosen yet", is_fixed=True)
            for r in self.kinds
            if r not in self.roles
        }
        imagination = Imagination(knowledge=self.mind.knowledge, context=self.mind.world.context)
        action = cast(self.mind, Request(action=self.action, roles=self.roles | others), imagination)
        self.mind.believer.update(imagination)
        self.roles = before
        player, found = getattr(action, role), []
        for expectation in self.mind.knowledge.expectations(self.action):
            check = expectation.check(action)
            if check.verdict is Verdict.VIOLATED and not expectation.is_repairable:
                if any(reading.frame is player for reading in check.readings):
                    found.append(f"it is not so that {expectation}")
        return tuple(found)
