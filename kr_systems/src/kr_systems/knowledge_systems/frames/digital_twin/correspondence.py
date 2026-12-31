"""
Which frame belongs to which semantic annotation.  Most of them have the same name, and for the others it is written
down here.  It is about classes only: which body is a cup is up to the semantic digital twin.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass, field

from krrood.utils import recursive_subclasses
from semantic_digital_twin.semantic_annotations import semantic_annotations as twin
from semantic_digital_twin.semantic_annotations.mixins import HasSupportingSurface
from semantic_digital_twin.world_description.world_entity import SemanticAnnotation

from kr_systems.knowledge_systems.frames import general_name

from kr_systems.knowledge_systems.frames.digital_twin import annotations as ours

Annotation = type[SemanticAnnotation]

SAME: dict[Annotation, str] = {
    twin.CounterTop: "Countertop",
    twin.ShelfLayer: "Shelf",
    twin.BottleCap: "ScrewCap",
    twin.Container: "Vessel",
    twin.Human: "Person",
    twin.Floor: "Floor",
}
"""Annotations and frames that mean the same under different names."""

ROOTS: dict[Annotation, str] = {
    HasSupportingSurface: "Surface",
    twin.Sink: "Surface",
    twin.Agent: "Robot",
}
"""What to take for an annotation of which nothing closer is known."""


NO_KINDS: tuple[Annotation, ...] = (
    twin.UnknownObject, ours.DescribedSurface, ours.NamedSpot, ours.Contents, ours.HouseholdState,
)  # fmt: skip
"""What does not say what something is."""


def is_concept(annotation: type) -> bool:
    """Whether it says what something is.  A mixin only says what it has or can do."""
    return (
        issubclass(annotation, SemanticAnnotation)
        and annotation not in NO_KINDS
        and annotation.__module__ in (twin.__name__, ours.__name__)
        and not annotation.__name__.startswith(("Has", "Is"))
    )


@dataclass(kw_only=True)
class Correspondence:
    """Finds the frame for an annotation, and the annotation for a frame."""

    same: dict[Annotation, str] = field(default_factory=lambda: dict(SAME))
    """More can be added for the annotations of another project."""

    def __post_init__(self) -> None:
        self._by_name: dict[str, Annotation] = {}
        self.annotations: tuple[Annotation, ...] = tuple(
            dict.fromkeys(
                annotation for annotation in recursive_subclasses(SemanticAnnotation) if is_concept(annotation)
            )
        )
        """All that say what something is."""
        for annotation in self.annotations:
            self._by_name[_plain(annotation.__name__)] = annotation
        for annotation in self.annotations:
            for name in vars(annotation).get("_synonyms", ()):
                self._by_name.setdefault(_plain(name), annotation)
        for annotation, name in self.same.items():
            self._by_name[_plain(name)] = annotation

    def frame_name(self, annotation: Annotation) -> str:
        """What the frame for exactly this annotation is called, whether there is one yet or not.  A TunaCan is a Can."""
        return self.same.get(annotation, general_name(annotation.__name__))

    def annotation(self, frame: str) -> Annotation | None:
        """The annotation that says that something is of this kind, or None if there is none."""
        return self._by_name.get(_plain(frame))

    def lineage(self, annotation: Annotation) -> list[Annotation]:
        """The annotation and the more general concepts behind it, the closest first."""
        return [general for general in annotation.__mro__ if is_concept(general)]

    def nearest_known(self, annotation: Annotation, knows: typing.Callable[[str], bool]) -> str | None:
        """The closest more general concept that there is a frame for."""
        for general in self.lineage(annotation)[1:]:
            if knows(self.frame_name(general)):
                return self.frame_name(general)
        return next((name for root, name in ROOTS.items() if issubclass(annotation, root)), None)


def _plain(name: str) -> str:
    """CounterTop, countertop and counter_top are the same word."""
    return re.sub(r"[^a-z0-9]", "", name.lower())
