"""
The frames that are shown in a picture, each once, with what fills their slots and how that is known.  Whoever puts a
picture together decides what to show.  How one frame looks in it is decided here.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field

from kr_systems.knowledge_systems.frames.boundary.representation import FilledSlot, FrameNode, Grounded
from kr_systems.knowledge_systems.frames.frame_classes.applicable_states import ONLY_FOR
from kr_systems.knowledge_systems.frames.frame_classes.designators import Designator
from kr_systems.knowledge_systems.frames.frame_classes.entities import Entity, Person, Robot, Surface
from kr_systems.knowledge_systems.frames.frame_classes.frame import Frame, Status
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.frame_classes.sides import OUTLINE, SIDES
from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.imagination import Imagination
from kr_systems.knowledge_systems.frames.knowledge.usage import BACKGROUND, use_of
from kr_systems.knowledge_systems.frames.mind.grounding import Certainty, Grounding

if typing.TYPE_CHECKING:
    from kr_systems.knowledge_systems.frames.mind.mind import Mind


@dataclass(kw_only=True)
class Gallery:
    mind: Mind
    imagination: Imagination
    nodes: dict[str, FrameNode] = field(default_factory=dict)
    ids: dict[int, str] = field(default_factory=dict)
    """The id of every frame instance shown so far."""
    questions: list[str] = field(default_factory=list)
    """Which of several things is meant, if that is unclear."""
    _kept: list[Frame] = field(default_factory=list)
    """Keeps the instances alive, since they are told apart by their identity."""
    _updated: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.knowledge = self.mind.knowledge
        self.settings = self.knowledge.settings
        self.context = self.imagination.context

    def change(self, name: str, **more: typing.Any) -> None:
        """Something is added to a frame that is shown already."""
        self.nodes[name] = dataclasses.replace(self.nodes[name], **more)

    def showing(self, entity: str) -> FrameNode | None:
        """The frame that is shown for something in the believed world."""
        for node in self.nodes.values():
            is_person = node.role == "person" and node.id == str(Designator(kind=node.kind, tag=entity))
            if is_person or node.grounding and node.grounding.entity == entity:
                return node
        return None

    def catch_up(self) -> None:
        """Tell things that are new in the imagination what is known of them.  The others have moved on."""
        for thing in list(self.imagination.things.values()):
            if id(thing) not in self._updated:
                self._updated.add(id(thing))
                self.mind.believer.update_thing(thing, self.imagination)

    def show(self, thing: Entity, grounding: Grounded | None = None) -> str:
        """
        Show a thing as it is before anything is done, and return its id.

        :param grounding: which entity it is, if that needs no working out.
        """
        if id(thing) in self.ids:
            return self.ids[id(thing)]
        self.catch_up()
        name = self.new_id(thing, self.name(thing))
        role = self._role(thing)
        self.add(thing, name, role, [])  # first, because frames can refer to each other
        self.change(name, slots=tuple(self.slots(thing)), grounding=grounding or self._found(thing, role))
        if role == "thing":
            self.change(name, to_find_out=self._to_find_out(thing))
            self._show_sides(thing, name)
        return name

    def _show_sides(self, thing: Entity, name: str) -> None:
        """The frame for each side that it was seen from, with what that side has told."""
        sides = self.mind.perception.sides.get(thing.individual or "", {})
        viewing, shown = self.knowledge.viewing, []
        known = {slot.name: slot for slot in self.nodes[name].slots}
        seen = {slot: filled.value for slot, filled in known.items() if filled.status == Status.OBSERVED.value}
        for side, features in sides.items():
            view = viewing.view(thing.kind, side)()
            slots = [FilledSlot(name="thing", frame=name, status="given")]
            if outline := features.get(OUTLINE):
                slots.append(FilledSlot(name=OUTLINE, value=outline, status=Status.OBSERVED.value))
            slots += [known[slot] for slot in features if slot in seen and view.tells(slot, features[slot])]
            others = (viewing.turn(thing.kind, seen, other, self.context) for other in SIDES if other not in sides)
            shown.append(self.new_id(view, f"{name} {view.words()}"))
            self.add(view, shown[-1], "side view", slots, elsewhere=tuple(map(str, others)))
        if shown:
            self.change(name, seen_as=tuple(shown))

    @staticmethod
    def _role(thing: Entity) -> str:
        return next((role for kind, role in ROLES.items() if isinstance(thing, kind)), "thing")

    def _found(self, thing: Entity, role: str) -> Grounded | None:
        """Which entity it was decided to be."""
        match role:
            case "part" if thing.individual:
                return Grounded(entity=thing.individual, certainty="given", reason="it was seen on the whole")
            case "surface":
                return self._shown_grounding(thing, self.mind.grounder.place_grounding(thing.kind))
            case "thing":
                return self._shown_grounding(thing, self.mind.grounder.grounding(thing.designator))
        return None

    def _to_find_out(self, thing: Entity) -> tuple[str, ...]:
        """What there is a question for in its frame, unless the answer is known."""
        asked, seen = {}, self.mind.memory.latest(thing.label)
        for enquiry in self.knowledge.enquiries_about(thing.kind):
            belief = thing.beliefs.get(enquiry.slot)
            if enquiry.slot in seen and belief is None:  # seen, although the frame has no slot for it yet
                continue
            if belief is None or belief.status in (Status.UNKNOWN, Status.DEFAULT):
                asked.setdefault(enquiry.slot, f"{enquiry.question} (before {' or '.join(enquiry.before)})")
        return tuple(asked.values())

    def _shown_grounding(self, thing: Entity, found: Grounding) -> Grounded:
        if found.certainty is Certainty.AMBIGUOUS:
            options = ", ".join([found.entity, *found.others])
            kind = self.mind.world.kinds.get(thing.kind, thing.kind)
            self.questions.append(f"Which {kind} is meant: {options}? I would take {found.entity}.")
        return Grounded(entity=found.entity, certainty=found.certainty.value, reason=found.reason, others=found.others)

    def slots(self, frame: Frame) -> list[FilledSlot]:
        known = self.knowledge.slots(type(frame), self.context)
        names = [f.name for f in dataclasses.fields(frame) if f.name not in HIDDEN and f.repr]
        filled = []
        for name in dict.fromkeys([*names, *known]):
            value, belief, slot = getattr(frame, name, None), frame.beliefs.get(name), known.get(name)
            status = belief.status.value if belief else "unknown" if value is None else "given"
            use = self._use(frame, slot)
            if value is None and slot is None and name in ONLY_FOR:  # that is no question for such a thing
                continue
            if isinstance(value, Surface) and type(value) is Surface and value.designator is None and belief:
                value = None  # it is somewhere, and nobody knows where
            if value is None:
                if belief and not (slot and slot.is_background and slot.transient):
                    unit, aspect = (slot.unit, slot.aspect) if slot else (None, "")
                    filled.append(FilledSlot(name=name, status="unknown", unit=unit, use=use, aspect=aspect))
            elif isinstance(value, Frame):
                if isinstance(value, Surface):  # there is one of each, and a goal may have been made apart from this
                    value = self.imagination.the(value.kind, Surface)
                confidence = belief.confidence if belief else 1.0
                filled.append(FilledSlot(name=name, frame=self.show(value), status=status, confidence=confidence))
            else:
                filled.append(
                    FilledSlot(
                        name=name,
                        value=value,
                        status=status,
                        confidence=belief.confidence if belief else 1.0,
                        unit=slot.unit if slot else None,
                        use=use,
                        aspect=slot.aspect if slot else "",
                        others=slot.alternatives if slot and status == Status.DEFAULT.value else (),
                        span=slot.usual_range if slot and status == Status.DEFAULT.value else None,
                    )
                )
        return [*filled, *self._said(frame, {slot.name for slot in filled})]

    def _said(self, frame: Frame, shown: set[str]) -> Iterator[FilledSlot]:
        """What somebody said to tell which one is meant, although its frame has no slot for that."""
        designator = getattr(frame, "designator", None)
        for name, value in designator.having if designator else ():
            if name in shown:
                continue
            if isinstance(value, str) and self.knowledge.knows(value):
                other = self.show(self.imagination.the(value, self.knowledge.kind(value)))
                yield FilledSlot(name=name, frame=other, status=Status.STATED.value)
            else:
                yield FilledSlot(name=name, value=value, status=Status.STATED.value)

    def _use(self, frame: Frame, slot: Slot | None) -> str:
        """Who reads what is known besides."""
        if slot is None or not slot.is_background:
            return ""
        return use_of(self.knowledge, frame.kind, slot.name) if isinstance(frame, Entity) else BACKGROUND

    def _background(self, frame: Frame, shown: list[FilledSlot]) -> Iterator[FilledSlot]:
        """What is known besides of a frame that is not filled with its defaults, such as a room or a story."""
        names = {slot.name for slot in shown}
        for name, slot in self.knowledge.slots(type(frame), self.context).items():
            if slot.is_background and name not in names:
                yield FilledSlot(
                    name=name,
                    value=slot.typical,
                    status="default",
                    confidence=slot.confidence,
                    unit=slot.unit,
                    use=BACKGROUND,
                    span=slot.usual_range,
                )

    def add(self, frame: Frame, name: str, role: str, slots: list[FilledSlot], **more: typing.Any) -> None:
        self.ids[id(frame)] = name
        self._kept.append(frame)
        kind = type(frame)
        self.nodes[name] = FrameNode(
            id=name,
            role=role,
            kind=frame.kind,
            lineage=tuple(k.__name__ for k in kind.lineage()),
            origin=self._origin(frame),
            said_by=self.knowledge.authors.get(frame.kind, "") if self._origin(frame) == "model" else "",
            is_provisional=self.knowledge.is_provisional(frame.kind),
            slots=(*slots, *([] if isinstance(frame, Entity) else self._background(frame, slots))),
            **more,
        )

    def _origin(self, frame: Frame) -> str:
        described = getattr(type(frame), "described_by", None)
        return described.origin if described else self.knowledge.origin(type(frame)).value

    def new_id(self, frame: Frame, name: str) -> str:
        """Things are called like their designators, and everything else is numbered."""
        taken = set(self.ids.values())
        number, option = 1, name
        while option in taken:
            number += 1
            option = f"{name} #{number}"
        self.ids[id(frame)] = option
        self._kept.append(frame)
        return option

    def name(self, thing: Frame) -> str:
        designator = getattr(thing, "designator", None)
        return str(designator) if designator else thing.kind

    def word(self, value: Frame | Value | None) -> str:
        if value is None:
            return "unknown"
        return self.name(value) if isinstance(value, Frame) else Slot().describe(value)

    def plain(self, value: Frame | Value) -> Value:
        return self.name(value) if isinstance(value, Frame) else value


ROLES: dict[type[Entity], str] = {Robot: "robot", Person: "person", Part: "part", Surface: "surface"}
HIDDEN = ("beliefs", "designator", "individual", "robot")
