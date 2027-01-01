"""
Turns what the camera shows into the robot's picture of the room.  A camera that names things is
believed.  Otherwise the recogniser works out what they are, and may change its mind later.
"""

from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.beliefs import BelievedWorld, Look, Sighting
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import ONLY_FOR
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.fixed import FIXED, contradicted
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part, PartOf
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene, Whereabouts
from kr_systems.knowledge_systems.frames.frame_classes.sides import OUTLINE, SIDE_VIEWS
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.describer import Looks
from kr_systems.knowledge_systems.frames.knowledge.evidence import is_far_off
from kr_systems.knowledge_systems.frames.knowledge.excusing import SIGNS_OF_DAMAGE, Excuse, Reason
from kr_systems.knowledge_systems.frames.knowledge.recognition import (
    Appearance,
    FrameMatcher,
    Recogniser,
    Recognition,
    Viewpoint,
)
from kr_systems.knowledge_systems.frames.knowledge.procedures import meant_instead
from kr_systems.knowledge_systems.frames.knowledge.uses import Misfit
from kr_systems.knowledge_systems.frames.knowledge.wording import CONFIDENCE, STANDS_FOR, Wording
from kr_systems.knowledge_systems.frames.mind.memory import Memory


@dataclass(kw_only=True)
class Perception:
    knowledge: KnowledgeBase
    world: BelievedWorld
    scene: Scene
    memory: Memory
    recogniser: Recogniser
    learning: bool = True
    lessons: list[str] = field(default_factory=list)
    """New kinds, in words."""
    shortcuts: list[str] = field(default_factory=list)
    """New entries of the similarity network, in words."""
    remarks: list[str] = field(default_factory=list)
    """What was unusual about things, and changes of mind."""
    recognised: dict[str, Recognition] = field(default_factory=dict)
    """For every individual that the camera did not name, what it was taken for last."""
    wanted: frozenset[str] = frozenset()
    """Kinds of things that are of use for what is to be done."""
    named_parts: set[str] = field(default_factory=set)
    """Parts of things that somebody outside has a name for."""
    sides: dict[str, dict[str, dict[str, Value]]] = field(default_factory=dict)
    """For every individual, what it looks like from each side that it was seen from."""
    _outlines_told: set[tuple[str, str]] = field(default_factory=set)
    _unnamed: dict[str, Sighting] = field(default_factory=dict)
    _places: dict[str, str] = field(default_factory=dict)
    """Where unnamed things were first seen, which is a hint at what they are."""
    _supposed: set[str] = field(default_factory=set)
    """Things of which only what is in them was named, so that what they are is no more than usual."""
    _version: int = -1
    _no_room_for: set[tuple[str, str]] = field(default_factory=set)
    """What was seen of such things, and nobody could say what it is."""
    _wondered: dict[tuple[str, ...], Misfit | None] = field(default_factory=dict)
    """What came of it when something was far from usual, so that it is asked once."""

    def look(self) -> None:
        """Take in everything that is in view, including things nobody asked about."""
        for place, look in self.world.looks():
            self._take_in(place, dataclasses.replace(look, things=[self._take_for_container(sighting=each) for each in look.things]))

    def _take_for_container(self, *, sighting: Sighting) -> Sighting:
        """
        Something that was named after a substance is what that is usually kept in, since nobody can take hold of milk.  What is
        in it is not forgotten: the world still says what it was called.
        """
        wording = Wording(knowledge=self.knowledge)
        if (substance := wording.substance(category=sighting.category)) is None:
            return sighting
        container = wording.container_of(substance)
        self._supposed.add(sighting.name)
        self._remark(f"{sighting.name} was named {substance}, so I take it for {self._article(container)} with that in it.")
        return dataclasses.replace(sighting, category=container)

    def _take_in(self, place: str, look: Look) -> None:
        first_look = not self.scene.has_seen(place)
        self.knowledge.kind_or_new(place, Surface)
        self.memory.kinds[place] = place
        if first_look:
            self.memory.find(place, "clear", look.has_room)
        for slot, value in look.surface_state.items():
            self.memory.find_state(place, slot, value, look.confidence.get(slot, 1.0))
        self._conclude(place, look.surface_state, Surface)
        self._think_again()
        if held := self.world.held and self._take_for_container(sighting=self.world.held):
            self.scene.things[held.name] = self._whereabouts(held, None)
            if held.category and self._is_hinted(held) is False:
                self._get_to_know(held)
        self.scene.see(
            place,
            look.has_room,
            {sighting.name: self._whereabouts(sighting, place) for sighting in look.things},
        )
        for sighting in look.things:
            if sighting.by_side:
                self.sides.setdefault(sighting.name, {}).update(sighting.by_side)
            if first_look and self.knowledge.kind(place).keeps_things:
                self.memory.find(sighting.name, "location", place, sighting.sure_of("location"))
            for slot, value in sighting.visible_features().items():
                if self._makes_sense(sighting.name, slot, value):
                    self.memory.find(sighting.name, slot, value, sighting.sure_of(slot))
            for slot, value in sighting.state.items():
                if self._makes_sense(sighting.name, slot, value):
                    self.memory.find_state(sighting.name, slot, value, sighting.sure_of(slot))
            self._conclude(sighting.name, sighting.state, Item)
            if sighting.category and self._is_hinted(sighting) is False:
                self._get_to_know(sighting)
                self._explain(sighting)
                self._hold_against_frame(sighting)
            self._see_parts(sighting)

    def _explain(self, sighting: Sighting) -> None:
        """Somebody named it, and it is damaged: a cup without a handle is still a cup, and its handle is broken."""
        if not any(sighting.state.get(sign) is True for sign in SIGNS_OF_DAMAGE):
            return
        seen = Appearance(features=sighting.features, context=self.world.context, view=self._viewpoint(sighting))
        matcher = FrameMatcher(knowledge=self.knowledge)
        reasons = matcher.reasons(matcher.fit(self.memory.kind_of(sighting.name), seen), seen, sighting.state)
        self._believe(sighting.name, [reason for reason in reasons if reason.reason is Reason.BROKEN])

    def _believe(self, name: str, reasons: typing.Iterable[Excuse]) -> None:
        """What an excuse implies is believed until somebody has a closer look."""
        for excuse in reasons:
            for slot, (value, sure) in excuse.implies.items():
                self.knowledge.make_room_for(slot, Item.__name__)
                if slot not in self.memory.latest(name):
                    self.memory.suspect(name, slot, value, sure)
            remark = f"{name} is still {self._article(self.memory.kind_of(name))}: {excuse.sentence}."
            if remark not in self.remarks:
                self.remarks.append(remark)

    def _hold_against_frame(self, sighting: Sighting) -> None:
        """
        Somebody named it, and nothing speaks against that for certain.  Still, the frame may have no place for what is seen, or it may
        be far from what is usual, and both set off what is attached to the frame for things that do not fit.
        """
        name, kind = sighting.name, self.memory.kind_of(sighting.name)
        if not self.knowledge.knows(kind) or name in self.memory.doubtful:
            return
        seen = sighting.visible_features() | {s: v for s, v in sighting.state.items() if not isinstance(v, bool)}
        for slot, value in seen.items():
            self._find_room_for(name, kind, slot, value)
        enough = self.knowledge.settings.recognising.sure_of_name
        far = {slot: v for slot, v in seen.items() if sighting.sure_of(slot) >= enough and self._is_far_off(kind, slot, v)}
        if far:
            self._wonder(name, kind, far)

    def _find_room_for(self, name: str, kind: str, slot: str, value: Value) -> None:
        """Something is seen that the frame has no slot for."""
        knowledge = self.knowledge
        if knowledge.has_slot(slot, kind) or slot in ONLY_FOR:
            return
        if self.learning and (kind, slot) not in self._no_room_for:
            found = knowledge.procedures.if_it_does_not_fit(kind, {slot: value})
            if found and found.lacks:
                self.lessons.append(f"{kind} has a slot now that it lacked: {slot}.")
        if not knowledge.has_slot(slot, kind):
            self._no_room_for.add((kind, slot))
            self._remark(f"{name} is reported with {slot} {Slot().describe(value)}. {self._no_slot(slot, kind)}")

    def _no_slot(self, slot: str, kind: str) -> str:
        meant = meant_instead(slot, self.knowledge.slots(self.knowledge.kind(kind)))
        return f"No frame has a slot for that, so I ignore it.{f' Is that {meant}?' if meant else ''}"

    def _is_far_off(self, kind: str, slot: str, value: Value) -> bool:
        """Whether a number is many times more or less than what is usual, if anybody has said of such things what is."""
        usual = self.knowledge.slots(self.knowledge.kind(kind)).get(slot)
        if isinstance(value, (bool, str)) or usual is None or not isinstance(usual.typical, float) or usual.transient:
            return False
        if self.knowledge.lacks(kind, slot) or usual.typical <= 0:
            return False
        return is_far_off(value, usual.usual_range or (usual.typical, usual.typical), self.knowledge.settings.learning.far_off)

    def _wonder(self, name: str, kind: str, far: dict[str, Value]) -> None:
        """
        It keeps the name that somebody gave it, since things differ.  If it may be something else, that is said, and nothing is learned
        from it about what it was called.
        """
        key = name, kind, *sorted(far)
        if key not in self._wondered:
            procedures = self.knowledge.procedures
            self._wondered[key] = procedures.if_it_does_not_fit(kind, far) if self.learning else None
        found, slots = self._wondered[key], self.knowledge.slots(self.knowledge.kind(kind))
        what = " and ".join(f"its {s} is {slots[s].describe(v)}, and usual is {slots[s]}" for s, v in far.items())
        because = f", because {found.because}" if found and found.because else ""
        remark = f"{name} is an unusual {kind}: {what}"
        if found and found.instead:
            remark += f". It may be {self._article(found.instead)} instead{because}"
            self.memory.set_doubtful(name, True)
            self.scene.reconsider(name, kind, True)
        elif found and found.lacks:
            remark += f". It may have to do with {found.lacks.replace('_', ' ')}{because}"
        self._remark(f"{remark}.")

    def _remark(self, remark: str) -> None:
        if remark not in self.remarks:
            self.remarks.append(remark)

    def _viewpoint(self, sighting: Sighting) -> Viewpoint:
        others = {side: seen for side, seen in sighting.by_side.items() if side != sighting.seen_from}
        return Viewpoint(seen_from=sighting.seen_from, wanted=self.wanted, others=others)

    def new_outlines(self) -> list[tuple[str, str, Value]]:
        """What things look like from the sides they were seen from, unless it is doubtful what they are."""
        found = [
            (name, side, features[OUTLINE])
            for name, sides in self.sides.items()
            for side, features in sides.items()
            if OUTLINE in features and (name, side) not in self._outlines_told and name not in self.memory.doubtful
        ]
        self._outlines_told |= {(name, side) for name, side, _ in found}
        return found

    def how_to_tell(self, name: str) -> str | None:
        """If a thing could be something else just as well: from where one would see which it is."""
        kind, sides = self.memory.kind_of(name), self.sides.get(name, {})
        if name not in self._unnamed or not sides:
            return None
        view = self._viewpoint(self._unnamed[name])
        seen = Appearance(features=self._features(name), context=self.world.context, view=view)
        for rival in FrameMatcher(knowledge=self.knowledge).rivals(kind, seen) if kind != Item.__name__ else ():
            if turns := self.knowledge.viewing.side_to_tell(kind, rival, sides, self.world.context):
                look = SIDE_VIEWS[turns[0].side].words()
                one, other = (f"{self._article(k)} has {turn.in_words()}" for k, turn in zip((kind, rival), turns))
                question = f"Is {name} {self._article(kind)} or {self._article(rival)}?"
                return f"{question} Seen {look}, {one} and {other}."
        return None

    def _conclude(self, name: str, seen: dict[str, Value], kind: type[Entity]) -> None:
        """What can be seen tells about what cannot: something that steams is most likely hot."""
        for cue in self.knowledge.cues.values():
            if seen.get(cue.sign) is True and cue.slot not in seen and issubclass(kind, self.knowledge.kind(cue.kind)):
                self.knowledge.make_room_for(cue.slot, cue.kind)
                self.memory.suspect(name, cue.slot, cue.value, cue.how_likely)
                article = "" if cue.value else "not "
                remark = f"{name} is most likely {article}{cue.slot}, because it is {cue.sign}: {cue.because}."
                if remark not in self.remarks:
                    self.remarks.append(remark)

    def _makes_sense(self, name: str, slot: str, value: Value) -> bool:
        """Whether a value is of the sort that the slot holds.  If not, it is said, and otherwise ignored."""
        kind = self.memory.kind_of(name)
        if not self.knowledge.knows(kind) or slot not in self.knowledge.slots(self.knowledge.kind(kind)):
            return True
        expected = self.knowledge.value_type(self.knowledge.kind(kind), slot)
        given = float if isinstance(value, int) and not isinstance(value, bool) else type(value)
        if given is expected:
            return True
        remark = f"{name} is reported with {slot} {Slot().describe(value)}, which cannot be, so I ignore that."
        if remark not in self.remarks:
            self.remarks.append(remark)
        return False

    def _see_parts(self, whole: Sighting) -> None:
        """Each part is held against its own frame, as the whole was."""
        for name, part in whole.parts.items():
            owner = self.memory.kind_of(whole.name)
            usual = self.knowledge.parts(self.knowledge.kind(owner)).get(name)
            if part.category:
                kind = self.knowledge.kind_or_new(self.knowledge.canonical(part.category), usual or Part)
            else:
                kind = usual or Part
            if (
                usual is None
                and self.learning
                and self.knowledge.learn_part(owner, PartOf(name=name, kind=kind.__name__, confidence=0.5))
            ):
                self.lessons.append(f"{owner} has a part that nobody mentioned: {name} ({kind.__name__}).")
            self.named_parts.add(part.name)
            self.memory.know_part(whole.name, name, part.name, kind)
            for slot, value in part.features.items():
                self.memory.find(part.name, slot, value, part.sure_of(slot))
            for slot, value in part.state.items():
                self.memory.find_state(part.name, slot, value, part.sure_of(slot))

    def _features(self, name: str) -> dict[str, Value]:
        weight = self.memory.latest(name).get("weight")
        return self._unnamed[name].features | ({"weight": weight} if weight else {})

    def _whereabouts(self, sighting: Sighting, place: str | None) -> Whereabouts:
        kind = self._kind_of(sighting, place)
        return Whereabouts(
            kind=kind,
            place=place,
            spot=sighting.spot if place else None,
            is_doubtful=sighting.name in self.memory.doubtful,
            is_broken=sighting.state.get("broken") is True and sighting.sure_of("broken") > 0.5,
            confidence=sighting.sure_of("location") if place else 1.0,
        )

    def _kind_of(self, sighting: Sighting, place: str | None) -> str:
        if self._is_hinted(sighting):
            return self._judge(sighting, place)
        if sighting.category:
            supposed = CONFIDENCE[STANDS_FOR] if sighting.name in self._supposed else 1.0
            self.memory.kind_confidence[sighting.name] = sighting.sure_of("category") * supposed
            kind = self.knowledge.case_of(self.knowledge.canonical(sighting.category), sighting.features)
            if kind in FIXED:  # so that it is known before it is held against what is seen
                self.knowledge.kind_or_new(kind, Item)
            if against := self._contradicted(kind, sighting):
                return self._try_another(kind, against, sighting, place)
            self.memory.kinds[sighting.name] = kind
            return kind
        if (known := self._unnamed.get(sighting.name)) and set(sighting.by_side) - set(known.by_side):
            self._unnamed[sighting.name] = dataclasses.replace(known, also_seen=sighting.by_side | known.also_seen)
            self._recognise(sighting.name)
        if known is None:
            self._unnamed[sighting.name] = sighting
            if place:
                self._places[sighting.name] = place
            self._recognise(sighting.name)
        return self.recognised[sighting.name].kind

    def _contradicted(self, kind: str, sighting: Sighting) -> dict[str, Value]:
        """What is always so for such things, but is clearly seen to be otherwise here."""
        if not self.knowledge.knows(kind):
            return {}
        enough = self.knowledge.settings.recognising.sure_of_name
        seen = {**sighting.visible_features(), **sighting.state}
        return contradicted(
            self.knowledge.kind(kind), {slot: v for slot, v in seen.items() if sighting.sure_of(slot) >= enough}
        )

    def _try_another(self, named: str, against: dict[str, Value], sighting: Sighting, place: str | None) -> str:
        """
        What something is that cannot be what it was named: the frame that fits what is seen, those of its family first, or else the
        closest more general one of which nothing is contradicted.  It stays doubtful, so nothing is learned from it.
        """
        name, lineage = sighting.name, self.knowledge.kind(named).lineage()
        kind = next(general.__name__ for general in lineage[1:] if not self._contradicted(general.__name__, sighting))
        if {"width", "height"} <= sighting.visible_features().keys():
            family = {each.__name__ for each in self.knowledge.kinds if self.knowledge.is_kind_of(each.__name__, kind)}
            view = dataclasses.replace(self._viewpoint(sighting), wanted=self.wanted | family)
            found = self.recogniser.recognise(sighting.features, place, self.world.context, view)
            if found.is_certain and not self._contradicted(found.kind, sighting):
                kind = found.kind
        seen = {**sighting.visible_features(), **sighting.state}
        if kind in {general.__name__ for general in lineage}:  # nothing special fits, but somebody may know
            misfit = self.knowledge.procedures.if_it_does_not_fit(named, {slot: seen[slot] for slot in against})
            kind = misfit.instead if misfit and misfit.instead else kind
        why = " and ".join(
            f"its {slot} is {Slot().describe(seen[slot])}, and that of a {named} is always {Slot().describe(always)}"
            for slot, always in against.items()
        )
        remark = f"{name} cannot be a {named}: {why}. I take it for {self._article(kind)}."
        if remark not in self.remarks:
            self.remarks.append(remark)
        self.memory.kinds[name] = kind
        self.memory.set_doubtful(name, True)
        return kind

    def _is_hinted(self, sighting: Sighting) -> bool:
        """Whether it was named, but so uncertainly that the name is no more than a hint."""
        return (
            sighting.category is not None
            and sighting.sure_of("category") < self.knowledge.settings.recognising.sure_of_name
        )

    def _judge(self, sighting: Sighting, place: str | None) -> str:
        """Hold the named frame against what is seen, and take another one if that fits better."""
        name, hint = sighting.name, self.knowledge.canonical(sighting.category)
        self.knowledge.kind_or_new(hint, Item)
        context, sure = self.world.context, sighting.sure_of("category")
        if against := self._contradicted(hint, sighting):
            return self._try_another(hint, against, sighting, place)
        found = self.recogniser.recognise(sighting.features, place, context, self._viewpoint(sighting))
        kind, remark = hint, f"It is not certain that {name} is a {hint} ({sure:.2f})."
        if found.is_certain and found.kind != hint:
            if self.recogniser.is_rather(found.kind, hint, sighting.features, context):
                kind = found.kind
                remark = f"{name} may have been named a {hint} ({sure:.2f}), but it looks like a {kind}."
        if remark not in self.remarks:
            self.remarks.append(remark)
        self.memory.kinds[name] = kind
        self.memory.set_doubtful(name, True)
        return kind

    def _think_again(self) -> None:
        """New frames may fit better what was seen before."""
        if self._version == self.knowledge.version:
            return
        for name in self._unnamed:
            if name in self.scene.things:
                self._recognise(name)
        self._version = self.knowledge.version

    def _recognise(self, name: str) -> None:
        features, before = self._features(name), self.recognised.get(name)
        viewpoint = self._viewpoint(self._unnamed[name])
        found = self.recogniser.recognise(features, self._places.get(name), self.world.context, viewpoint)
        if found.kind == Item.__name__ and (before is None or before.excuse is None):
            looks = Looks(features=features, context=self.world.context)
            if suggested := self.knowledge.adviser.suggest_kind(looks):
                found = Recognition(kind=suggested, excuse=f"{suggested}, which was suggested", tried=found.tried)
        if found.link and self.learning and self.knowledge.learn_similarity(found.link):
            self.shortcuts.append(str(found.link))
        self._take_for(name, found)

    def _take_for(self, name: str, found: Recognition) -> None:
        before = self.recognised.get(name)
        self.recognised[name] = found
        self.memory.kinds[name] = found.kind
        self.memory.set_doubtful(name, not found.is_certain)
        if name in self.scene.things:
            self.scene.reconsider(name, found.kind, not found.is_certain)
        if before and before.kind not in (found.kind, Item.__name__):
            self.remarks.append(f"{name} is no {before.kind} after all, but {self._article(found.kind)}.")
        if found.excuse and (before is None or before.excuse != found.excuse):
            self.remarks.append(f"{name} is taken for a {found.excuse}.")
        self._believe(name, found.reasons)

    def _article(self, kind: str) -> str:
        return "something unfamiliar" if kind == Item.__name__ else f"a {kind}"

    def _get_to_know(self, sighting: Sighting) -> None:
        """Now that a thing nobody could describe has been seen, ask again."""
        name = self.knowledge.canonical(sighting.category)
        self.knowledge.kind_or_new(name, Item)
        if not self.knowledge.is_bare(name):
            return
        parent = self.knowledge.kind(name).__base__
        looks = Looks(features=sighting.features, context=self.world.context)
        if descriptions := self.knowledge.adviser.describe(name, parent, looks):
            for description in descriptions:
                self.knowledge.learn_kind(description)
            self.lessons.append(f"{name} is new. {descriptions[-1].summary}")
