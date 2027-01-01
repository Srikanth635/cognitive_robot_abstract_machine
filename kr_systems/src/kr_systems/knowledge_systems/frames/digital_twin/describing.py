"""
Starting frames from semantic annotations.  An annotation class says what sort of thing something is, which parts it has
and what was measured of it.  That is the skeleton of a frame: its parent, its parts and some of its background.
Everything else that people know, such as how heavy a mug is, where it is kept and what it is good for, is up to another
describer, for example a language model.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import typing
from collections.abc import Iterator
from dataclasses import dataclass, field

from krrood.random_events.interval import SimpleInterval
from kr_systems.cram_interface.things import (
    HasBottleCap,
    HasHandle,
    HasSupportingSurface,
    IsGraspable,
    IsPartWholeRelationship,
    IsQualityRelationship,
    MassDensity,
    PhysicalThickness,
    Quality,
    Ripeness,
    semantic_annotations as twin,
)

from kr_systems.knowledge_systems.frames import (
    ENTITIES,
    Default,
    Describer,
    Description,
    KnowledgeBase,
    Origin,
    PartOf,
    Slot,
    Trait,
)

from kr_systems.knowledge_systems.frames.digital_twin.correspondence import Annotation, Correspondence

SURE = 0.9
"""How much to trust what the semantic digital twin says of a whole class."""
SOURCE = "from the semantic digital twin"

PURPOSES: dict[type, str] = {
    twin.DrinkingContainer: "drinking",
    twin.CookingContainer: "cooking",
    twin.CuttingKnife: "cutting",
    twin.PouringCup: "pouring",
}
"""What the name of a class says that its things are good for."""

MATERIALS: tuple[tuple[MassDensity, str], ...] = (
    (MassDensity.steel, "steel"),
    (MassDensity.glass, "glass"),
    (MassDensity.cardboard, "cardboard"),
    (MassDensity.paper, "paper"),
    (MassDensity.polyurethane_foam, "foam"),
)
"""The word for what something is made of that is as dense as that by default."""

HOUSEHOLD = (twin.Food, twin.Container, twin.Cookware, twin.Tableware, twin.Tool, twin.Cloth)
"""The families of things that household tasks are about.  The annotations go further, up to aeroplanes."""
NOT_FOR_THINGS = (twin.Elevator, twin.Floor)
"""What has a supporting surface, although nobody keeps anything there."""


class Modelled(Trait):
    """Background that the semantic digital twin knows, whoever described the rest of the frame."""

    def as_slot(self, origin: str) -> Slot:
        return super().as_slot(Origin.WORLD_MODEL.value)


@dataclass(frozen=True, kw_only=True)
class Facts:
    """What the class of an annotation says about its things."""

    summary: str
    defaults: dict[str, Default]
    parts: tuple[PartOf, ...]
    serves: tuple[str, ...]
    traits: tuple[Trait, ...]

    @classmethod
    def of(cls, annotation: Annotation) -> typing.Self:
        defaults = {}
        if issubclass(annotation, HasHandle) and not issubclass(annotation, twin.Cutlery):  # that is all handle
            defaults["has_handle"] = Default(value=True, confidence=SURE, because=SOURCE)
        if issubclass(annotation, twin.Container):
            defaults["open_at"] = Default(value="top", confidence=SURE, because=SOURCE)
        qualities = qualities_of(annotation)
        material = next((word for q in qualities.values() for density, word in MATERIALS if q == density), None)
        if material:
            defaults["material"] = Default(value=material, confidence=SURE, because=SOURCE)
        cap = PartOf(name="cap", kind="ScrewCap", confidence=SURE)
        return cls(
            summary=" ".join((annotation.__doc__ or annotation.__name__).split("\n\n")[0].split()),
            defaults=defaults,
            parts=(cap,) if issubclass(annotation, HasBottleCap) else (),
            serves=tuple(purpose for kind, purpose in PURPOSES.items() if issubclass(annotation, kind)),
            traits=(*_measured(qualities), *_built_of(annotation)),
        )

    def beyond(self, general: Facts) -> Facts:
        """Without what it inherits."""
        return dataclasses.replace(
            self,
            defaults={n: d for n, d in self.defaults.items() if general.defaults.get(n) != d},
            parts=tuple(part for part in self.parts if part not in general.parts),
            traits=tuple(trait for trait in self.traits if trait not in general.traits),
        )


def qualities_of(annotation: Annotation) -> dict[str, Quality]:
    """What was measured for a whole class, by the names of its fields."""
    fields = [f for f in dataclasses.fields(annotation) if _is_about(f, IsQualityRelationship)]
    found = {f.name: f.default_factory() for f in fields if f.default_factory is not dataclasses.MISSING}
    return {name: quality for name, quality in found.items() if isinstance(quality, Quality)}


def _is_about(declared: dataclasses.Field, relationship: type) -> bool:
    return any(isinstance(note, relationship) for note in declared.metadata.values())


def _measured(qualities: dict[str, Quality]) -> Iterator[Trait]:
    """Numbers in the units of the frames.  A frame holds the middle of what was measured, and says how far it goes."""
    for quality in qualities.values():
        match quality:
            case PhysicalThickness():
                yield _number("wall_thickness", quality.value, 1000.0, "mm")


def _number(name: str, value: SimpleInterval, factor: float, unit: str) -> Trait:
    lower, upper = (float(f"{bound * factor:.4g}") for bound in (value.lower, value.upper))
    spread = f", {lower:g} to {upper:g} {unit}" if lower != upper else ""
    middle = float(f"{(lower + upper) / 2:.4g}")
    return Modelled(name=name, value=middle, confidence=SURE, unit=unit, because=f"{SOURCE}{spread}")


def _built_of(annotation: Annotation) -> Iterator[Trait]:
    """Which parts such a thing can have, and that it ripens."""
    for declared in dataclasses.fields(annotation):
        if _is_about(declared, IsPartWholeRelationship) and declared.name not in ("handle", "bottle_cap"):
            yield Modelled(name=f"has_{declared.name}", value=True, confidence=SURE, because=SOURCE)
        if _is_about(declared, IsQualityRelationship) and Ripeness.__name__ in str(declared.type):
            yield Modelled(name="ripens", value=True, confidence=SURE, because=SOURCE)


@dataclass(kw_only=True)
class AnnotationDescriber(Describer):
    """
    Describes whatever has an annotation class by that, and lets another describer fill in the rest.  Where both say
    something, the other one is right about what is usual, and the annotation about the family.  The other one may only name a
    closer family within that, or a substance, and what a thing looks like only counts within that as well.
    What has no annotation is described by the other one alone.
    """

    other: Describer
    correspondence: Correspondence = field(default_factory=Correspondence)

    @property
    def origin(self) -> str:
        return self.other.origin

    @property
    def name(self) -> str:
        return self.other.name

    @property
    def kind_names(self):
        return self.other.kind_names

    @property
    def written_actions(self):
        return self.other.written_actions

    def on_file(self, kind):
        """What the other describer has on file, in the family that :meth:`parent_of` says."""
        return self._in_its_family(described=self.other.on_file(kind))

    def parent_of(self, kind: str) -> str | None:
        """
        The family that the annotation says, also if another one is on file: a fridge is a cabinet.  What is on file counts for
        what has no annotation, and if it is a closer family within that one or a substance, such as milk.
        """
        annotation, written = self.correspondence.annotation(kind), self.other.parent_of(kind)
        general = list(map(self.correspondence.frame_name, self.correspondence.lineage(annotation)[1:])) if annotation else []
        if written is None:
            return general[0] if general and not self.other.on_file(kind) else None
        said = next((name for name in general if self.other.on_file(name) or name in self._families_with_a_class), None)
        return written if said is None or {said, "Substance"} & self._families_on_file(kind=kind) else said

    @functools.cached_property
    def _families_with_a_class(self) -> dict[str, set[str]]:
        """The families that somebody wrote a class for, each with everything above it and the states that it can be in."""
        return {kind.__name__: {general.__name__ for general in kind.__mro__} for kind in ENTITIES}

    def _families_on_file(self, *, kind: str) -> set[str]:
        """Everything that a kind is according to the other describer alone."""
        above, found = self.other.parent_of(kind), set()
        while above and above not in found:
            found |= self._families_with_a_class.get(above, {above})
            above = self.other.parent_of(above)
        return found

    def _add_what_it_inherits(self, *, written: Description) -> Description:
        """A description on file with all that is on file for the families above it."""
        family = written.parent
        while general := self.other.on_file(family):
            names = {trait.name for trait in written.traits}
            written = dataclasses.replace(
                written,
                defaults=general.defaults | written.defaults,
                traits=(*written.traits, *(trait for trait in general.traits if trait.name not in names)),
                applicable_states=tuple(dict.fromkeys((*written.applicable_states, *general.applicable_states))),
                serves=written.serves or general.serves,
            )
            family = general.parent
        return written

    def _in_its_family(self, *, described: Description | None) -> Description | None:
        """
        The same description in the family that :meth:`parent_of` says, with what it has from the family that it is in on file
        and without what is on file for the new one anyway.  What is not on file stays as it is.
        """
        if described is None or not self.other.on_file(described.name):
            return described
        family = self.parent_of(described.name)
        if family is None or family == described.parent:
            return described
        described = dataclasses.replace(self._add_what_it_inherits(written=described), parent=family)
        while family and (general := self.on_file(family)):
            described = dataclasses.replace(
                described,
                defaults={slot: each for slot, each in described.defaults.items() if general.defaults.get(slot) != each},
                traits=tuple(each for each in described.traits if each not in general.traits),
                applicable_states=tuple(
                    each for each in described.applicable_states if each not in general.applicable_states
                ),
            )
            family = general.parent
        states = self._families_with_a_class.get(family, set())
        return dataclasses.replace(
            described, applicable_states=tuple(each for each in described.applicable_states if each not in states)
        )

    def meaning_of(self, *asked):
        return self.other.meaning_of(*asked)

    # What annotations are good for --------------------------------------------------------

    def describe(self, knowledge, name, parent, looks=None):
        bound = self._familiar(knowledge, parent)
        if self.parent_of(name) != self.other.parent_of(name):  # the other one has it in another family of things
            bound = bound.lineage()[-2]
        described = self.other.describe(knowledge, name, bound, looks)
        described = tuple(self._in_its_family(described=each) for each in described)
        for general in described[:-1]:  # the families that are on file come first, so that this one can be put there
            if self.other.on_file(general.name) and not knowledge.knows(general.name):
                knowledge.kind_or_new(general.name, knowledge.kind(general.parent))
        described = tuple(each for each in described if each.name == name or not knowledge.knows(each.name))
        for each in described:
            if self.other.on_file(each.parent) and not knowledge.knows(each.parent):
                knowledge.kind_or_new(each.parent, parent)
        annotation = self.correspondence.annotation(name)
        if annotation and described and self._only_looks_like_it(
            knowledge=knowledge, annotation=annotation, described=described[-1]
        ):
            described = ()
        if annotation is None or (looks is not None and not described and knowledge.knows(name)):
            return described  # there is nothing new
        family = self._family(knowledge, annotation, parent.__name__)
        if not family:
            return described
        by_name = {description.name: description for description in described}
        result, general = [], None
        for index, member in enumerate(family):
            facts = Facts.of(member)
            own = facts.beyond(Facts.of(family[index - 1])) if index else facts
            called = name if member is annotation else self.correspondence.frame_name(member)
            general = general or self._parent(knowledge, member, parent.__name__)
            said = by_name[called].parent if called in by_name else knowledge.closest(called, parent)
            if said and (
                self.other.on_file(called)  # so that it is in the same family whether it is met first or read first
                or self._says_more(knowledge, said, general) or not self._fits(knowledge, by_name.get(called), general)
            ):
                general, result = said, []
            result.append(self._description(knowledge, called, general, own, by_name.get(called)))
            general = called
        return tuple(result)

    def _only_looks_like_it(
        self, *, knowledge: KnowledgeBase, annotation: Annotation, described: Description
    ) -> bool:
        """Whether a thing was taken for what it looks like, although its annotation puts it in another family."""
        general = [self.correspondence.frame_name(each) for each in self.correspondence.lineage(annotation)[1:]]
        if described.origin is not Origin.BORROWED or not general:
            return False
        return not any(knowledge.knows(each) and knowledge.is_kind_of(described.parent, each) for each in general)

    @staticmethod
    def _says_more(knowledge: KnowledgeBase, said: str, general: str) -> bool:
        """
        Whether the family that the other describer names is a better one than that of the annotations: a mug is a cup, of
        which much is known, and a drinking container, of which the annotations only say that there are some.
        """
        if not knowledge.knows(said) or knowledge.origin(knowledge.kind(said)) is Origin.WORLD_MODEL:
            return False
        is_skeleton = not knowledge.knows(general) or knowledge.origin(knowledge.kind(general)) is Origin.WORLD_MODEL
        return is_skeleton or knowledge.is_kind_of(said, general)

    @staticmethod
    def _fits(knowledge: KnowledgeBase, described: Description | None, general: str) -> bool:
        """
        Whether everything that was said of a thing makes sense in that family.  A tin of tuna is food for the
        annotations, but whoever says how much it holds means a vessel.
        """
        if described is None or not knowledge.knows(general) or not knowledge.knows(described.parent):
            return True
        return set(described.defaults) <= set(knowledge.slots(knowledge.kind(general)))

    @staticmethod
    def _familiar(knowledge: KnowledgeBase, kind: type) -> type:
        """The closest family that is more than a skeleton.  Whatever something looks like is in there, if anywhere."""
        while knowledge.origin(kind) is Origin.WORLD_MODEL:
            kind = kind.__base__
        return kind

    def closest_frame(self, *, knowledge: KnowledgeBase, annotation: Annotation) -> str | None:
        """
        The frame that is there already for things of an annotation: their own, or else the one that :meth:`describe` would put theirs
        under.  None if nothing is known of such things.  Nothing is learned from asking.
        """
        says_nothing = "Fixture"  # whatever is no thing and no surface is put there
        root = self.correspondence.nearest_known(annotation, lambda name: False)
        root = root or ("Item" if issubclass(annotation, IsGraspable) else says_nothing)
        for member in self.correspondence.lineage(annotation):
            name = self.correspondence.frame_name(member)
            if knowledge.knows(name):
                return name
            general = self.correspondence.nearest_known(member, knowledge.knows) or root
            said = knowledge.nearest_by_name(name=name, parent=knowledge.kind(root))
            if said and knowledge.knows(said) and self._says_more(knowledge, said, general):
                return said
        return None if root == says_nothing else root

    def describe_background(self, knowledge, frame):
        others = self.other.describe_background(knowledge, frame)
        annotation = self.correspondence.annotation(frame)
        if annotation is None or not knowledge.knows(frame):
            return others
        said = {trait.name for trait in others} | set(knowledge.slots(knowledge.kind(frame)))
        return (*others, *(trait for trait in Facts.of(annotation).traits if trait.name not in said))

    def household(self) -> list[Annotation]:
        """Every annotation class for something that household tasks are about, the general ones first."""
        found = dict.fromkeys(
            annotation
            for annotation in self.correspondence.annotations
            if issubclass(annotation, HOUSEHOLD)
            or (issubclass(annotation, HasSupportingSurface | twin.Sink) and not issubclass(annotation, NOT_FOR_THINGS))
        )
        return sorted(found, key=lambda annotation: (len(self.correspondence.lineage(annotation)), annotation.__name__))

    def start(self, knowledge: KnowledgeBase) -> list[str]:
        """
        Give a knowledge base a starting frame for every annotation class of the household, before anything was seen.

        :return: the names of those that are new.
        """
        new = []
        for annotation in self.household():
            name = self.correspondence.frame_name(annotation)
            if not knowledge.knows(name):
                bound = "Item" if issubclass(annotation, IsGraspable) else "Surface"
                before = {kind.__name__ for kind in knowledge.kinds}
                knowledge.kind_or_new(name, knowledge.kind(bound))
                new += [kind.__name__ for kind in knowledge.kinds if kind.__name__ not in before]
            else:
                knowledge.enrich(name)
        return new

    def _family(self, knowledge: KnowledgeBase, annotation: Annotation, bound: str) -> list[Annotation]:
        """
        The annotation and those between it and what there is a frame for, the most general first.  Empty if things of
        that annotation cannot play the role that is asked for.
        """
        top = self._parent(knowledge, annotation, bound)
        if top is None:
            return []
        root = HasSupportingSurface if knowledge.is_kind_of(top, "Surface") else IsGraspable
        between = itertools.takewhile(
            lambda general: not knowledge.knows(self.correspondence.frame_name(general)),
            [general for general in self.correspondence.lineage(annotation)[1:] if issubclass(general, root)],
        )
        return [*reversed(list(between)), annotation]

    def _parent(self, knowledge: KnowledgeBase, annotation: Annotation, bound: str) -> str | None:
        """The closest frame above it.  That is at least what is asked for, if it is something of that sort at all."""
        nearest = self.correspondence.nearest_known(annotation, knowledge.knows)
        if nearest is None:
            nearest = "Item" if issubclass(annotation, IsGraspable) else None
        if nearest is None:
            return None
        if knowledge.is_kind_of(nearest, bound):
            return nearest
        return bound if knowledge.is_kind_of(bound, nearest) else None

    def _description(
        self, knowledge: KnowledgeBase, name: str, parent: str, facts: Facts, said: Description | None
    ) -> Description:
        if said is None:
            said = Description(name=name, parent=parent, summary=facts.summary, origin=Origin.WORLD_MODEL)
        parts = {part.name: part for part in (*facts.parts, *said.parts)}
        slots = knowledge.slots(knowledge.kind("Item" if knowledge.knows(parent) is False else parent))
        taken = {trait.name for trait in said.traits} | set(slots)
        return dataclasses.replace(
            said,
            parent=parent,
            defaults={n: d for n, d in facts.defaults.items() if n in slots and slots[n].confidence < d.confidence}
            | said.defaults,
            serves=said.serves or facts.serves,
            parts=tuple(parts.values()),
            traits=(*said.traits, *(trait for trait in facts.traits if trait.name not in taken)),
        )

    # What is up to the other one ----------------------------------------------------------

    def describe_slot(self, *asked):
        return self.other.describe_slot(*asked)

    def other_places(self, *asked):
        return self.other.other_places(*asked)

    def place_of_contents(self, *asked):
        return self.other.place_of_contents(*asked)

    def other_vessels(self, *asked):
        return self.other.other_vessels(*asked)

    def tell_more(self, *asked):
        return self.other.tell_more(*asked)

    def suggest_kind(self, *asked):
        return self.other.suggest_kind(*asked)

    def describe_action(self, *asked):
        return self.other.describe_action(*asked)

    def name_filler(self, *asked):
        return self.other.name_filler(*asked)

    def describe_event(self, *asked):
        return self.other.describe_event(*asked)

    def describe_scene(self, *asked):
        return self.other.describe_scene(*asked)

    def describe_scenario(self, *asked):
        return self.other.describe_scenario(*asked)

    def describe_state(self, *asked):
        return self.other.describe_state(*asked)

    def describe_situation(self, *asked):
        return self.other.describe_situation(*asked)

    def describe_story(self, *asked):
        return self.other.describe_story(*asked)

    def are_same(self, *asked):
        return self.other.are_same(*asked)

    def ask_again(self, *asked):
        return self.other.ask_again(*asked)

    def object_to(self, *asked):
        return self.other.object_to(*asked)
