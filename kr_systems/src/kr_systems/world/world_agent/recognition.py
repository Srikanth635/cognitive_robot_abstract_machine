"""
What CRAM recognises in a world of which nobody has said what its furniture is.

The rules of CRAM go by joints, and for some kinds by the names of the bodies. What they
find can be wrong, so it can be told from what somebody has said.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from weakref import WeakSet

from krrood.patterns.classproperty import classproperty
from typing_extensions import ClassVar

from kr_systems import StaysWhileThingsMove, ValueOf, YesOrNo
from kr_systems.cram_interface.things import (
    Furniture,
    HasMovableJoint,
    HasRootBody,
    WorldReasoner,
)
from kr_systems.cram_interface.world import Body, SemanticAnnotation, World


class WhenToRecognise(StrEnum):
    """
    In which worlds CRAM is asked to recognise the furniture.
    """

    NEVER = "never"
    IF_NOBODY_HAS_SAID = "if nobody has said what the furniture is"
    """
    A world in which somebody has named some of it stays as it is.
    """

    ALWAYS = "always"
    """
    Also where somebody has named some of it, for whatever has no name yet.
    """


@dataclass(kw_only=True)
class NamesTheUnnamed(WorldReasoner):
    """
    Has CRAM recognise what nobody has said anything of. What somebody has said stays.
    """

    _recognised: ClassVar[WeakSet[SemanticAnnotation]] = WeakSet()
    """
    Every annotation that was recognised, in any world, as all agents have to know it.
    """

    _looked_at: ClassVar[WeakSet[Body]] = WeakSet()
    """
    Every body that was there when a world was looked at, so that no agent looks again.
    """

    @classmethod
    def has_recognised(cls, *, annotation: SemanticAnnotation) -> bool:
        """
        :return: Whether an annotation was recognised, and nobody has said it.
        """
        return annotation in cls._recognised

    def name_furniture(self) -> None:
        """
        Adds what CRAM recognises to the world, and remembers that it did.

        It changes the world, so it is called while nothing moves. Nothing is done if
        there is no new body, or the world has regions already, which CRAM's rules
        cannot read.
        """
        bodies = self.world.bodies_with_collision
        if self._looked_at.issuperset(bodies) or self.world.regions:
            return
        self._looked_at.update(bodies)
        before = {*map(id, self.world.semantic_annotations)}
        self.infer_semantic_annotations()
        self._recognised.update(
            each for each in self.world.semantic_annotations if id(each) not in before
        )

    def _hold_in_world(self, *, semantic_annotation: SemanticAnnotation) -> None:
        """
        :meth:`WorldReasoner._hold_in_world`, but only for a body without a name.
        """
        if (
            isinstance(semantic_annotation, HasRootBody)
            and semantic_annotation.root in self._bodies_with_a_name()
        ):
            return
        super()._hold_in_world(semantic_annotation=semantic_annotation)

    def _bodies_with_a_name(self) -> set[Body]:
        """
        :return: The bodies of which somebody has said what they are.
        """
        return {
            each.root
            for each in self.world.semantic_annotations
            if isinstance(each, HasRootBody)
            and not self.has_recognised(annotation=each)
        }


def is_furniture_named(*, world: World) -> bool:
    """
    :return: Whether anything in a world is said to be furniture or a part of it.
    """
    return any(
        isinstance(each, Furniture | HasMovableJoint)
        for each in world.semantic_annotations
    )


@dataclass(eq=False, kw_only=True)
class IsRecognised(StaysWhileThingsMove, YesOrNo):
    """
    Whether CRAM has recognised by itself what something is, and nobody has said it.
    """

    thing: SemanticAnnotation
    """
    What the digital twin says of a body.
    """

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        return NamesTheUnnamed.has_recognised(annotation=self.thing)


@dataclass(eq=False, kw_only=True)
class BodiesWithoutMeaning(StaysWhileThingsMove, ValueOf):
    """
    The bodies with a shape of which the digital twin does not say what they are, nor
    that they are a part of something.
    """

    world: World
    """
    The world.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "world"

    def __call__(self) -> list[Body]:
        known = {
            body
            for each in self.world.semantic_annotations
            for body in each.kinematic_structure_entities
        }
        return [each for each in self.world.bodies_with_collision if each not in known]
