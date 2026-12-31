"""
Asks the frames about an action designator of Coraplex.  The designator says what is to be done and leaves some fields open,
the digital twin says what there is, and the frames say what is usual::

    advisor = DesignatorAdvisor(generator=FrameGenerator(knowledge=knowledge), reader=WorldReader(world=world, context="kitchen"))
    for advice in advisor.advise(a(PouringAction)(target_container=bowl, arm=arm), substance="Milk"):
        print(advice)

Nothing is written into the designator, and nothing is carried out.  Poses, grasps and arms are left to Coraplex.
"""  # fmt: skip

from __future__ import annotations

import itertools
import typing
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from kr_systems.knowledge_systems.frames import (
    ActionInput,
    Beliefs,
    Filler,
    FrameGenerator,
    Representation,
    RoleChoice,
)
from kr_systems.knowledge_systems.frames.digital_twin import WorldReader
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.knowledge_systems.frames.coraplex.advice import Advice, FieldAdvice
from kr_systems.knowledge_systems.frames.coraplex.correspondence import TRANSLATIONS, Composite, RoleField, Translation, steps_of
from kr_systems.knowledge_systems.frames.coraplex.designators import Designator, DesignatorField, State, owner_in
from kr_systems.knowledge_systems.frames.coraplex.exceptions import DesignatorError
from kr_systems.knowledge_systems.frames.coraplex.outcome import ROBOT, Expected, Outcome, OutcomeReader, carried_out, place_of

USUAL = ("usual", "instead")
"""How well something has to fit to be suggested."""


@dataclass(kw_only=True)
class DesignatorAdvisor:
    generator: FrameGenerator
    reader: WorldReader
    """For the world that the designator is about."""
    translations: Mapping[str, Translation | Composite] = field(default_factory=lambda: dict(TRANSLATIONS))

    def advise(self, designator: typing.Any, **known: str) -> list[Advice]:
        """
        What the frames say about each step of a designator, in order.

        :param designator: a pattern for an action, or an action.
        :param known: roles of the frame that Coraplex has no field for, with the kind of what plays them, such as
            ``substance="Milk"``.
        :raises DesignatorError: if there is no frame for such an action, or if it is about something that the frames
            cannot be told about.
        """
        said = Designator.of(designator)
        steps = steps_of(said.name, self.translations)
        if not steps:
            raise DesignatorError(f"No frame is known for {said.name}, only for {', '.join(self.translations)}.")
        composite = self.translations[said.name]
        same = composite.same if isinstance(composite, Composite) else ()
        readings = [self._read(step, said) for step in steps]
        for role in same:
            self._share(role, readings)
        named = {filler.entity for reading in readings for filler in reading.roles.values() if filler.entity}
        named |= {entity for reading in readings for entities in reading.candidates.values() for entity in entities}
        beliefs, advice = self._beliefs(named), []
        for reading in readings:
            advice.append(self._advice(said, reading, beliefs, known))
            beliefs = carried_out(beliefs, advice[-1].leads_to)
        return advice

    def check(self, advice: Advice, **chosen: HasRootBody) -> Outcome:
        """
        Hold what the frame after an action says against the digital twin.  To be asked once that step has ended.  It only
        reads and reports, and nothing is changed or decided by it.

        :param chosen: for roles that the frames left open, what was chosen in the end, such as ``target=mug``.
        :raises DesignatorError: if the frame has no such role, or if something is not in the believed world.
        """
        name = advice.frame.kind if advice.frame else advice.designator
        roles = {found.role for found in advice.fields if found.role}
        names = {}
        for role, thing in chosen.items():
            if role not in roles:
                raise DesignatorError(f"{name} has no role {role} here, only {', '.join(sorted(roles))}.")
            if (found := self._name_of(thing.root)) is None:
                raise DesignatorError(f"Nothing is known about what was chosen as {role}.")
            names[role] = found
        return OutcomeReader(reader=self.reader).compare(name, (*advice.leads_to, *advice.if_chosen), names)

    # From Coraplex to the frames ------------------------------------------------------

    def _read(self, step: Translation, said: Designator) -> Reading:
        reading = Reading(step=step)
        for role, place in step.roles.items():
            found = said.field(place.path)
            if found is None:
                raise DesignatorError(f"{said.name} has no field {place.path}. See check_against for what has changed.")
            filler, candidates = self._filler(found, place)
            if filler:
                reading.roles[role] = filler
            elif candidates is not None:
                reading.candidates[role] = candidates
        return reading

    @staticmethod
    def _share(role: str, readings: list[Reading]) -> None:
        """What is picked up is what is put down, so it is enough to say it once."""
        said = next((reading.roles[role] for reading in readings if role in reading.roles), None)
        listed = next((reading.candidates[role] for reading in readings if role in reading.candidates), None)
        for reading in readings:
            if said and role not in reading.roles:
                reading.roles[role] = said
                reading.candidates.pop(role, None)
            elif listed and role not in reading.roles:
                reading.candidates.setdefault(role, listed)

    def _filler(self, found: DesignatorField, place: RoleField) -> tuple[Filler | None, tuple[str, ...] | None]:
        """What fills a role, or the entities that it is to be chosen from, or neither."""
        if found.state is State.STATED:
            if isinstance(found.value, Match):  # something of a kind, and not a certain one
                kind = self.reader.correspondence.frame_name(found.value._type_)
                return Filler(kind=kind), None
            return Filler(entity=self._entity(found, _owner(found.value, place))), None
        if found.state is not State.CANDIDATES:
            return None, None
        if found.candidates is None:
            owner = owner_in(found.value, place.owner) if place.owner else None
            return (Filler(entity=self._entity(found, owner)), None) if owner is not None else (None, None)
        entities = tuple(dict.fromkeys(self._entity(found, _owner(value, place)) for value in found.candidates))
        if len(entities) == 1:  # many grasps, but of one object
            return Filler(entity=entities[0]), None
        return None, entities

    def _entity(self, found: DesignatorField, value: typing.Any) -> str:
        """
        What something is called in the believed world.

        :raises DesignatorError: if it is not in there.
        """
        name = None
        match value:
            case Pose3Dimensional():
                name = self.reader.surface_under(self._place(value))
            case Pose2Dimensional():
                name = self.reader.surface_near(self._place(value.pose))
            case Body():
                name = self._name_of(value)
            case HasRootBody():
                name = self._name_of(value.root)
        if name is None:
            raise DesignatorError(f"Nothing is known about what {found.path} is: {type(value).__name__}.")
        return name

    def _place(self, pose: Pose3Dimensional) -> typing.Any:
        world = self.reader.world
        if pose.reference_frame is None:
            return pose.to_np()[:3, 3]
        return world.transform(spatial_object=pose, target_frame=world.root).to_np()[:3, 3]

    def _name_of(self, body: Body) -> str | None:
        """Several annotations can be about one body, and the beliefs have one of them."""
        thing = next((thing for thing in self.reader.things() if thing.root.id == body.id), None)
        return self.reader.name_of(thing) if thing else None

    def _beliefs(self, named: set[str]) -> Beliefs:
        """The world as it is, with what is in shut furniture if the designator is about something in there."""
        surfaces = self.reader.usable_surfaces()
        on = {name: {*map(self.reader.name_of, things)} for name, things in self.reader.things_by_surface(surfaces).items()}  # fmt: skip
        looking_at = [n for n, surface in surfaces.items() if not self.reader.is_shut(surface) or on[n] & named]
        beliefs = self.reader.beliefs(looking_at=looking_at)
        held = {beliefs.held.name} if beliefs.held else set()
        if lost := named - {*surfaces}.union(held, *on.values()):
            raise DesignatorError(f"Nothing says where {', '.join(sorted(lost))} is. It has to be on a surface.")
        return beliefs

    # And back -------------------------------------------------------------------------

    def _advice(self, said: Designator, reading: Reading, beliefs: Beliefs, known: Mapping[str, str]) -> Advice:
        roles = reading.roles | {role: Filler(kind=kind) for role, kind in known.items()}
        given = ActionInput(text=said.name, action=reading.step.frame, roles=roles, candidates=reading.candidates)
        representation = self.generator.understand(given, beliefs).representation()
        fields = tuple(self._fields(said, reading, representation))
        expected = tuple(self._leads_to(fields, beliefs, representation))
        return Advice(
            designator=said.name,
            fields=fields,
            representation=representation,
            leads_to=tuple(each for each in expected if each.entity or each.role == ROBOT),
            if_chosen=tuple(each for each in expected if not each.entity and each.role != ROBOT),
        )

    def _leads_to(self, fields: tuple[FieldAdvice, ...], beliefs: Beliefs, shown: Representation) -> Iterator[Expected]:
        """The frame after the action, with entities where the frame itself only has kinds."""
        if not shown.goals or (after := (frame := shown.frame(shown.goals[0])).ends_as) is None:
            return
        plays: dict[str, tuple[str, ...]] = {}
        best: dict[str, tuple[str, ...]] = {}
        author = frame.said_by or None
        open_roles = {found.role for found in fields if found.choice and found.choice.equally_usual}
        for found in fields:
            usual = [c.entity for c in found.choice.candidates if c.fit in USUAL] if found.choice else []
            if found.role and (names := tuple(dict.fromkeys(n for n in (found.entity, *usual) if n))):
                plays[found.role] = names
                if found.choice:
                    top = min(c.rank for c in found.choice.candidates if c.fit in USUAL) if usual else None
                    best[found.role] = tuple(c.entity for c in found.choice.candidates if c.fit in USUAL and c.rank == top)
        knowledge = self.generator.knowledge
        holds = {a.slot: a.holds for a in knowledge.transition(knowledge.action(frame.kind)).after.aspects}
        for slot in after.slots:
            role, _, name = slot.name.partition(".")
            entity = None if role == ROBOT else plays.get(role, (None,))[0]
            if slot.status == "unknown" or (entity is None and role != ROBOT):
                continue  # nobody can tell
            if role in open_roles:
                if name not in ("location", "present"):  # where it is does not depend on who is chosen
                    yield Expected(slot=slot.name, entity=None, value=slot.value, said_by=author)
            elif name != "location":
                yield Expected(slot=slot.name, entity=entity, value=slot.value, said_by=author)
            elif places := self._places(holds.get(slot.name), plays, open_roles, beliefs):
                first = best.get((holds.get(slot.name) or ""), ())
                yield Expected(
                    slot=slot.name, entity=entity, places=places, said_by=author,
                    first_choice=first if len(first) < len(places) else (),
                )  # fmt: skip

    @staticmethod
    def _places(
        holds: str | None, plays: Mapping[str, tuple[str, ...]], open_roles: set[str | None], beliefs: Beliefs
    ) -> tuple[str, ...]:
        """Which surfaces are meant by the name of a role, or by where that was before."""
        role, _, slot = (holds or "").partition(".")
        if not slot:
            return plays.get(role, ())
        is_known = slot == "location" and role in plays and role not in open_roles
        at = place_of(plays[role][0], beliefs) if is_known else None
        return (at,) if at else ()

    def _fields(self, said: Designator, reading: Reading, shown: Representation) -> Iterator[FieldAdvice]:
        choices = {choice.role: choice for choice in shown.choices}
        role_at = {place.path: role for role, place in reading.step.roles.items()}
        for found in said.fields:
            if not found.path.startswith(reading.step.at):
                continue  # it belongs to another step
            if role := role_at.get(found.path):
                yield self._role_advice(found, role, reading, choices.get(role), shown)
            elif (at := reading.step.stands_at.get(found.path)) and found.state is not State.STATED:
                yield self._standing_advice(found, at, choices.get(at), shown)
            else:
                yield FieldAdvice(field=found)

    def _standing_advice(
        self, found: DesignatorField, role: str, choice: RoleChoice | None, shown: Representation
    ) -> FieldAdvice:
        """Where to stand follows from what the action is about, and is as open as that is."""
        if choice and choice.equally_usual:
            remark = f"depends on the {role}: {' and '.join(choice.equally_usual)} are equally usual"
            return FieldAdvice(field=found, remark=remark)
        place = self._place_of(role, shown)
        suggested = self._annotations([place])
        remark = f"usually at {place}" if place else ""
        return FieldAdvice(field=found, suggested=suggested, by_rank=(suggested,) if suggested else (), remark=remark)

    def _role_advice(
        self, found: DesignatorField, role: str, reading: Reading, choice: RoleChoice | None, shown: Representation
    ) -> FieldAdvice:
        if choice is None:
            filler = reading.roles.get(role)
            return FieldAdvice(field=found, role=role, entity=str(filler) if filler else None)
        usual = [candidate.entity for candidate in choice.candidates if candidate.fit in USUAL]
        ranked = itertools.groupby((c for c in choice.candidates if c.fit in USUAL), key=lambda c: c.rank)
        by_rank = tuple(self._annotations(c.entity for c in group) for _, group in ranked)
        names = dict.fromkeys([*([choice.chosen] if choice.chosen else []), *usual])
        suggested = self._annotations(names)
        unfit = [annotation for annotation in suggested if not self._is_accepted(annotation, found)]
        remark = ""
        if unfit:
            remark = (
                f"Coraplex wants a {found.type.__name__} here, and the digital twin does not say that of "
                f"{', '.join(map(self.reader.name_of, unfit))}"
            )
        return FieldAdvice(
            field=found,
            role=role,
            entity=choice.chosen,
            choice=choice,
            suggested=suggested,
            by_rank=by_rank,
            remark=remark,
        )

    def _annotations(self, names: typing.Iterable[str | None]) -> tuple[HasRootBody, ...]:
        return tuple(annotation for name in names if name and (annotation := self.reader.find(name)))

    @staticmethod
    def _is_accepted(annotation: HasRootBody, found: DesignatorField) -> bool:
        """Whether Coraplex takes it for this field.  Of a body, a pose or a grasp, that says nothing."""
        if not isinstance(found.type, type) or not issubclass(found.type, HasRootBody):
            return True
        return isinstance(annotation, found.type)

    @staticmethod
    def _place_of(role: str, shown: Representation) -> str | None:
        """The surface that something is on, or the surface itself, if it is there."""
        if not shown.goals:
            return None
        filler = shown.frame(shown.frame(shown.goals[0]).slot(role).frame)
        if filler.role != "surface":
            at = filler.slot("location").frame
            if at is None:
                return None
            filler = shown.frame(at)
        return filler.grounding.entity if filler.grounding else None


@dataclass(kw_only=True)
class Reading:
    """What a designator says about one step, in the words of the frames."""

    step: Translation
    roles: dict[str, Filler] = field(default_factory=dict)
    candidates: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _owner(value: typing.Any, place: RoleField) -> typing.Any:
    return getattr(value, place.owner) if place.owner else value
