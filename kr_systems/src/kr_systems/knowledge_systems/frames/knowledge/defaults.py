"""
What is typical: the slots of every frame with what was learned applied, and the reasons for them.
"""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Iterator

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import (
    APPLICABLE_STATES,
    NEEDED_FOR,
    ONLY_FOR,
    applicable_states_of,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item
from kr_systems.knowledge_systems.frames.frame_classes.expectations import Expectation
from kr_systems.knowledge_systems.frames.frame_classes.fixed import fixed_facts
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedExpectation, NewSlot
from kr_systems.knowledge_systems.frames.frame_classes.materials import name_for
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value, accepted_kind, own_slots
from kr_systems.knowledge_systems.frames.frame_classes.transitions import Transition
from kr_systems.knowledge_systems.frames.knowledge.classes import Classes
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Origin
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Reasoned, Source, agree, layers
from kr_systems.knowledge_systems.frames.knowledge.settings import Settings
from kr_systems.knowledge_systems.frames.knowledge.store import Store
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim, Trust

A_GUESS = 0.2
"""How sure a frame is of what it only says so that there is some value."""
OF_ITS_MATERIAL = ("washing_care",)
"""What depends on what a thing is made of, unless somebody said how it is for the thing itself."""

UNKNOWN_SIZE = 1.0
"""How unlike something counts as that has no usual size, such as a whole family.  What is known to be alike comes first."""


class Defaults:
    def __init__(self, store: Store, classes: Classes, settings: Settings):
        self._store = store
        self._classes = classes
        self._settings = settings
        self._layers = layers(settings.learning)
        self._reasoned: dict[tuple[type[Frame], str | None], dict[str, Reasoned]] = {}
        self._reasoned_state = (0, 0)
        """The state of the store that this was worked out for."""
        self._signs: tuple[int, tuple[str, ...]] | None = None
        self.sort_evidence()

    def sort_evidence(self) -> None:
        """Have it at hand by frame and slot."""
        self._evidence_by_slot: dict[tuple[str, str], list[Evidence]] = collections.defaultdict(list)
        for item in self._store.evidence:
            self._evidence_by_slot[item.kind, item.slot].append(item)

    def evidence_for(self, frame: str, slot: str) -> list[Evidence]:
        """The list itself, for whoever adds to it."""
        return self._evidence_by_slot[frame, slot]

    def parts(self, kind: type[Entity]) -> dict[str, type[Part]]:
        """What things of a kind are made of, by the names of the slots."""
        slots = self.slots(kind).values()
        return {
            slot.name: self._classes.kind(slot.typical)
            for slot in slots
            if slot.is_part and self._classes.knows(slot.typical)
        }

    def sharing(self, kind: type[Entity], slot: str) -> tuple[str, type[Part]] | None:
        """The part that a slot is really about: a jar is open if its cap is."""
        return next(((name, part) for name, part in self.parts(kind).items() if slot in part.shares), None)

    def expected_surfaces(self, scene: type[Scene], context: str | None = None) -> dict[str, Slot]:
        """Which surfaces such a room has, or has not, going by the frame and by the rooms that were seen."""
        name = scene.__name__
        slots = {s: Slot(name=s, typical=True, confidence=c, yes_or_no=True) for s, c in scene.usual_surfaces.items()}
        for kind, surface in list(self._evidence_by_slot):
            if kind == name:
                reasoned = Reasoned(slot=slots.get(surface, Slot(name=surface, yes_or_no=True)), reasons=())
                for layer in self._layers:
                    reasoned = layer.refine(reasoned, self._evidence_by_slot[kind, surface], context)
                slots[surface] = reasoned.slot
        return slots

    def usual_contents(self, surface: str, context: str | None = None) -> dict[str, float]:
        """What is usually kept on a surface, with confidences, surest first."""
        places = {
            kind.__name__: self.slots(kind, context)["location"]
            for kind in self._classes.kinds
            if issubclass(kind, Item)
        }
        here = {name: slot.confidence for name, slot in places.items() if slot.typical == surface}
        return dict(sorted(here.items(), key=lambda entry: -entry[1]))

    def substitutes(self, name: str) -> list[str]:
        """Kinds that serve the same purpose, the most similar first: in size, and in what else is known of both."""
        kind = self._classes.kind(name)
        purposes = set(self.purposes(kind))

        def difference(other: type[Entity]) -> float:
            mine, its = self.slots(kind), self.slots(other)
            sizes = [(mine[s].typical, its[s].typical) for s in ("width", "height") if s in mine and s in its]
            known = [s for s, slot in mine.items() if slot.is_background and s in its and its[s].typical is not None]
            unlike = sum(not agree(mine[s].typical, its[s].typical, self._settings.learning.tolerance) for s in known)
            compared = [abs(a - b) / max(a, b) for a, b in sizes if a and b]
            unknown = UNKNOWN_SIZE if not compared and any(a for a, _ in sizes) else 0.0
            return unknown + sum(compared) + self._settings.recognising.unlike * unlike

        own = kind.lineage()  # it is one of those already
        options = [k for k in self._classes.kinds if k not in own and purposes & set(self.purposes(k))]
        return [k.__name__ for k in sorted(options, key=difference)]

    def purposes(self, kind: type[Entity]) -> tuple[str, ...]:
        """What such things are good for."""
        learned = [p for a in kind.lineage() for p in self._store.learned_purposes.get(a.__name__, ())]
        return tuple(dict.fromkeys([*getattr(kind, "serves", ()), *learned]))

    def slots(self, kind: type[Frame], context: str | None = None) -> dict[str, Slot]:
        """All slots including inherited ones, with what was learned applied."""
        return {name: reasoned.slot for name, reasoned in self.reasoned_slots(kind, context).items()}

    def reasoned_slots(self, kind: type[Frame], context: str | None = None) -> dict[str, Reasoned]:
        """Like :meth:`slots`, with reasons.  Without a context, the stereotype."""
        state = (self._store.version, self._store.recorded)
        if state != self._reasoned_state:
            self._reasoned, self._reasoned_state = {}, state
        if (kind, context) not in self._reasoned:
            self._reasoned[kind, context] = self._reason(kind, context)
        return dict(self._reasoned[kind, context])

    def _reason(self, kind: type[Frame], context: str | None) -> dict[str, Reasoned]:
        result: dict[str, Reasoned] = {}
        for ancestor in reversed(kind.lineage()):
            name = ancestor.__name__
            declared = [*own_slots(ancestor).values(), *self._store.learned_slots.get(name, [])]
            for slot in declared:
                reason = f"{name} class, {slot.origin or self._classes.origin(ancestor).value}: {slot}"
                result[slot.name] = self._trusted(name, Reasoned(slot=slot, reasons=(reason,)), result.get(slot.name))
            for slot_name, reasoned in result.items():
                if evidence := self._evidence_by_slot.get((name, slot_name)):
                    for layer in self._layers:
                        reasoned = layer.refine(reasoned, evidence, context)
                    result[slot_name] = reasoned
        self._keep_fixed(kind, result)
        self._share(result, context)
        applicable = self._applicable_states(kind, result) if issubclass(kind, Entity) else ()
        makes_sense = {
            name: reasoned
            for name, reasoned in result.items()
            if (needed := ONLY_FOR.get(name)) is None or needed in applicable or reasoned.slot.typical is not None
        }
        self._follow_material(makes_sense, context)
        return makes_sense

    @staticmethod
    def _keep_fixed(kind: type[Frame], result: dict[str, Reasoned]) -> None:
        """What is always so stays, whatever was described, seen or said of such things."""
        for name, value in fixed_facts(kind).items():
            if name in result:
                slot = dataclasses.replace(result[name].slot, typical=value, confidence=1.0, alternatives=(), span=None)
                result[name] = result[name].refined(slot, "always so, since it would be something else otherwise")

    def _follow_material(self, result: dict[str, Reasoned], context: str | None) -> None:
        """What nobody said of the thing itself is supposed to be as for what such things are usually made of."""
        if "material" not in result:
            return
        for name in OF_ITS_MATERIAL:
            if name in result and result[name].slot.typical is None:
                usual = result["material"].slot.usual
                if (known := self._by_material(result[name].slot, usual, context)).typical is not None:
                    reason = f"going by its material, {' or '.join(map(str, usual))}"
                    result[name] = dataclasses.replace(result[name].refined(known, reason), is_of_material=True)

    def _by_material(self, slot: Slot, materials: dict[Value, float], context: str | None) -> Slot:
        """How likely each value is, given how likely each material is."""
        chances: dict[Value, float] = collections.defaultdict(float)
        for word, chance in materials.items():
            if not self._classes.knows(name := name_for(word)):
                continue
            if said := self.slots(self._classes.kind(name), context).get(slot.name):
                for value, sure in said.usual.items():
                    chances[value] += chance * sure
        ranked = sorted(((value, round(chance, 2)) for value, chance in chances.items()), key=lambda entry: -entry[1])
        if not ranked:
            return slot
        (typical, confidence), *others = ranked
        return dataclasses.replace(slot, typical=typical, confidence=confidence, alternatives=tuple(others))

    def if_made_of(self, kind: type[Entity], material: str, context: str | None = None) -> dict[str, Slot]:
        """What is different from what is usual for its kind if a thing is made of this."""
        found = {
            name: self._by_material(dataclasses.replace(reasoned.slot, typical=None), {material: 1.0}, context)
            for name, reasoned in self.reasoned_slots(kind, context).items()
            if reasoned.is_of_material
        }
        return {name: slot for name, slot in found.items() if slot.typical is not None}

    def applicable_states(self, kind: type[Entity]) -> tuple[str, ...]:
        """Which states apply to such things: what their classes say, what turned out, and what applies to a part of them."""
        return self._applicable_states(kind, self.reasoned_slots(kind))

    def _applicable_states(self, kind: type[Entity], known: dict[str, Reasoned]) -> tuple[str, ...]:
        found = {*applicable_states_of(kind), *(NEEDED_FOR[state] for state in kind.shares if state in NEEDED_FOR)}
        for ancestor in kind.lineage():
            found |= {*self._store.learned_applicable_states.get(ancestor.__name__, ())}
            slots = (*own_slots(ancestor).values(), *self._store.learned_slots.get(ancestor.__name__, ()))
            shared = [part for part in slots if part.is_part and self._classes.knows(part.typical)]
            found |= {
                NEEDED_FOR[s] for part in shared for s in self._classes.kind(part.typical).shares if s in NEEDED_FOR
            }
        ruled_out = {
            n for n, a in APPLICABLE_STATES.items() if a.unless in known and known[a.unless].slot.typical is True
        }
        return tuple(name for name in APPLICABLE_STATES if name in found - ruled_out)

    def is_declared(self, slot: str, kind: type[Frame]) -> bool:
        """Whether some class above has such a slot, even if it makes no sense for this kind as far as is known."""
        return any(
            slot in own_slots(ancestor)
            or any(slot == own.name for own in self._store.learned_slots.get(ancestor.__name__, ()))
            for ancestor in kind.lineage()
        )

    def _trusted(self, frame: str, said: Reasoned, inherited: Reasoned | None) -> Reasoned:
        """What a model said counts no more than it can be relied on.  If it cannot, what is inherited stays."""
        claim = self.claim(frame, said.slot.name)
        if claim is None or not agree(claim.value, said.slot.typical, 0.0):
            return said
        if claim.trust is Trust.PLAUSIBLE:
            sure = min(said.slot.confidence, self._settings.trusting.at_most)
            return Reasoned(
                slot=dataclasses.replace(said.slot, confidence=sure), reasons=(f"{said.reasons[0]}, {claim}",)
            )
        kept = inherited or Reasoned(slot=dataclasses.replace(said.slot, typical=None, confidence=0.0), reasons=())
        return Reasoned(slot=kept.slot, reasons=(*kept.reasons, f"not used: {said.reasons[0]}, {claim}"))

    def claim(self, frame: str, slot: str) -> Claim | None:
        """What a model said of a slot of this very frame."""
        return next((claim for claim in self._store.claims.get(frame, ()) if claim.slot == slot), None)

    def lacks(self, kind: type[Frame], slot: str) -> bool:
        """
        Whether nobody has said yet what is usual for this very kind.  What a mere skeleton of a frame has from its
        family is no answer: whether cereal is kept where food is in general depends on what else was seen.  Nor is a
        mere guess about all things, such as that they weigh 0.3 kg.
        """
        if (known := self.slots(kind).get(slot)) is None:
            return False
        is_skeleton = self._classes.origin(kind) in (Origin.WORLD_MODEL, Origin.BORROWED)
        is_guess = is_skeleton or known.confidence <= A_GUESS
        return known.typical is None or is_guess and not self.is_of_its_own(kind, slot)

    def is_of_its_own(self, kind: type[Frame], slot: str) -> bool:
        """Whether a default comes from this very frame, and not from its family."""
        learned = self._store.learned_slots.get(kind.__name__, [])
        said = own_slots(kind).get(slot) or next((known for known in learned if known.name == slot), None)
        return said is not None and said.typical is not None

    def trust(self, kind: type[Frame], slot: str) -> Trust | None:
        """
        How far the default of a slot can be relied on, by now.  None if there is none, or nobody doubts it because
        it was written by a person.
        """
        claim, seen = self.basis(kind, slot)
        return self._borne_out(claim, seen) if claim or seen else None

    def basis(self, kind: type[Frame], slot: str) -> tuple[Claim | None, list[Evidence]]:
        """What the default of a slot rests on besides what a person wrote: what a model said, and what was observed of it."""
        if slot in fixed_facts(kind):
            return None, []
        for ancestor in kind.lineage():
            name, claim = ancestor.__name__, self.claim(ancestor.__name__, slot)
            declared = slot in own_slots(ancestor) or any(
                known.name == slot for known in self._store.learned_slots.get(name, [])
            )
            seen = self._evidence_by_slot.get((name, slot), [])
            if claim or seen or declared:
                return claim, seen
        return None, []

    def said_before_looking(self, *, kind: type[Frame], slot: str) -> Claim | Slot | None:
        """What the default of a slot was before anything was observed: the word of a model, or else what was written.  None if nobody said anything."""
        for ancestor in kind.lineage():
            if claim := self.claim(ancestor.__name__, slot):
                return claim
            learned = self._store.learned_slots.get(ancestor.__name__, [])
            for written in (*own_slots(ancestor).values(), *learned):
                if written.name == slot and written.typical is not None:
                    return written
        return None

    def _borne_out(self, claim: Claim | None, seen: list[Evidence]) -> Trust:
        """What observations make of a claim.  What a person said last settles it."""
        if claim is None or any(e.source is Source.PERSON for e in seen):
            return Trust.CONFIRMED
        learning, enough = self._settings.learning, self._settings.trusting.enough
        for_it = sum(e.weight for e in seen if agree(e.value, claim.value, learning.tolerance))
        against = sum(e.weight for e in seen) - for_it
        if max(for_it, against) < enough:
            return claim.trust
        return Trust.CONFIRMED if for_it >= against else Trust.DISPUTED

    def _share(self, result: dict[str, Reasoned], context: str | None) -> None:
        """What nobody knows of the whole may be known of the part that shares the slot."""
        for name, part in [(name, reasoned.slot) for name, reasoned in result.items() if reasoned.slot.is_part]:
            if not self._classes.knows(part.typical):
                continue
            kind = self._classes.kind(part.typical)
            for slot in kind.shares:
                of_part = self.reasoned_slots(kind, context)[slot]
                if slot in result and result[slot].slot.typical is None and of_part.slot.typical is not None:
                    known = dataclasses.replace(
                        result[slot].slot, typical=of_part.slot.typical, confidence=of_part.slot.confidence
                    )
                    result[slot] = result[slot].refined(known, f"that of its {name}, a {part.typical}")

    def value_type(self, kind: type[Frame], slot_name: str) -> type:
        """Whether a slot's default is a truth value, a number or a word.  A frame is stood for by the name of its kind."""
        for ancestor in kind.lineage():
            for slot in self._store.learned_slots.get(ancestor.__name__, []):
                if slot.name == slot_name and slot.is_part:
                    return str
                if slot.name == slot_name:
                    return str if slot.is_text else bool if slot.yes_or_no else float
        accepted = accepted_kind(kind, slot_name)
        if issubclass(accepted, (Frame, str)):
            return str
        return float if issubclass(accepted, float) else accepted

    def signs(self) -> tuple[str, ...]:
        """What is out of the ordinary if it is true of a thing, going by every frame that says so."""
        if self._signs is None or self._signs[0] != self._store.version:
            learned = [slot for slots in self._store.learned_slots.values() for slot in slots]
            found = dict.fromkeys(slot.name for slot in (*self._described_slots(), *learned) if slot.is_sign)
            self._signs = self._store.version, tuple(found)
        return self._signs[1]

    def _described_slots(self) -> Iterator[NewSlot]:
        frames = (self._classes.situations, self._classes.events, self._classes.states, self._store.learned_actions)
        return (slot for described in frames for frame in described.values() for slot in frame.new_slots)

    def slot_like(self, name: str, kind: type[Frame]) -> Slot | None:
        """
        What a slot looks like that such things lack so far, going by those that have it, the closest relatives first.  Without a
        default, and None if nothing has it, or if it says what something is like at one moment.
        """
        for general in kind.lineage():
            for other in self._classes.kinds if issubclass(kind, Entity) else self._classes.actions:
                if issubclass(other, general) and (known := self.slots(other).get(name)):
                    if known.is_part or name in ONLY_FOR or self.is_about_a_moment(known):
                        return None
                    is_text = self.value_type(other, name) is str
                    yes_or_no = self.value_type(other, name) is bool
                    return Slot(name=name, unit=known.unit, yes_or_no=yes_or_no, is_text=is_text, is_background=True)
        return None

    def is_about_a_moment(self, slot: Slot) -> bool:
        """Whether it says how a thing is just now.  That is so as well if it is true or not, and something that can be done changes it."""
        if slot.transient:
            return True
        described = (*self._store.learned_actions.values(), *self._classes.events.values())
        changed = (aspect.slot for each in described for aspect in (*each.before, *each.after))
        return slot.yes_or_no and any(name.rpartition(".")[2] == slot.name for name in changed)

    def slots_to_come(self) -> list[NewSlot]:
        """What things can be like according to the frame of an event, an action or a state, but have no slot for yet."""
        found = {(slot.kind, slot.name): slot for slot in self._described_slots()}
        return [slot for (kind, name), slot in found.items() if not self.is_declared(name, self._classes.kind(kind))]

    def new_slot(self, name: str) -> NewSlot | None:
        """How a frame describes a slot that things did not have from the start."""
        if described := next((slot for slot in self._described_slots() if slot.name == name), None):
            return described
        for kind, slots in self._store.learned_slots.items():
            if slot := next((slot for slot in slots if slot.name == name and slot.yes_or_no), None):
                return NewSlot(
                    kind=kind, name=name, yes_or_no=True, unit=None, transient=slot.transient, is_sign=slot.is_sign
                )
        return None

    def described_slot(self, name: str, kind: str) -> NewSlot | None:
        """How a frame that is about such things describes a slot, whether they have it by now or not."""
        return next(
            (s for s in self._described_slots() if s.name == name and self._classes.is_kind_of(kind, s.kind)), None
        )

    def has_slot(self, name: str, kind: str) -> bool:
        """Whether such things have it, or some frame says that they can."""
        return (
            self.described_slot(name, kind) is not None
            or hasattr(self._classes.kind(kind), name)
            or name in self.slots(self._classes.kind(kind))
        )

    def expectations(self, action: type[Action]) -> list[Expectation]:
        """What it takes for granted, in the order in which that is usually brought about."""
        return action.written_expectations()

    def transition(self, action: type[Action]) -> Transition:
        """The frame an action starts from and the one it leads to."""
        expected = self.expectations(action)
        return action.transition(x.condition for x in expected if isinstance(x, GeneratedExpectation))

    def sightings(self, name: str, slot: str) -> list[Evidence]:
        return list(self._evidence_by_slot.get((name, slot), []))

    def noted(self, name: str) -> list[Evidence]:
        """Everything that was ever noted of one frame."""
        return [evidence for (kind, _), found in self._evidence_by_slot.items() if kind == name for evidence in found]

    def observed_slots(self, name: str) -> set[str]:
        """Everything that was ever observed of a kind, apart from what events did to it."""
        return {slot for kind, slot in self._evidence_by_slot if kind == name and slot.isidentifier()}

    def roles_of(self, name: str) -> list[type[Frame]]:
        """What a kind has to be, going by the roles in generated actions that it usually plays."""
        usual = {(usual.action, usual.role) for usual in self._store.usual_fillers if usual.filler == name}
        for action in self._store.learned_actions.values():
            usual |= {(action.name, role.name) for role in action.roles if role.typical == name}
        return [accepted_kind(self._classes.action(action), role) for action, role in usual]
