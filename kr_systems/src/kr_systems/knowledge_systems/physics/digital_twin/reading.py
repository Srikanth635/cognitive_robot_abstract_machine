"""
What the digital twin says of a thing that matters for mechanics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from kr_systems import NOT_KNOWN, NotKnown, ValueOf, WorldFacts, YesOrNo
from krrood.random_events.interval import SimpleInterval
from kr_systems.knowledge_systems.physics.system import Description, PhysicsSystem
from kr_systems.knowledge_systems.physics.things import Origin, Trait, TraitName
from scipy.spatial import ConvexHull
from kr_systems.cram_interface.things import HasRim, HasRootBody
from typing_extensions import Any
from kr_systems.world.world_agent import (
    FillLevelOf,
    IsUpright,
    KnownMassOf,
    NotedOf,
    SlidingFrictionOf,
    agent_for,
)

# %% what the world agent has no question for


@dataclass(eq=False, kw_only=True)
class MassByDensityOf(ValueOf):
    """
    Between which masses a thing is by the density of its material, in kilograms.

    Its shape may be modelled as hollow although the density is that of the full thing,
    as with a carton of milk. So it may weigh as much as if it had no hollow in it.
    """

    thing: HasRootBody
    """
    The thing.
    """

    def __call__(self) -> SimpleInterval:
        body = self.thing.root
        material = self.thing.material_of(body=body)
        if material is None or not body.has_collision():
            return NOT_KNOWN
        lightest = material.mass_when_filling(shapes=body.collision)
        volume = sum(shape.volume for shape in body.collision)
        filled_volume = max(volume, body.combined_mesh.convex_hull.volume)
        return Trait.closed_range(
            lower=lightest, upper=lightest * filled_volume / volume
        )


@dataclass(eq=False, kw_only=True)
class BaseRadiusOf(ValueOf):
    """
    How far the middle of an upright thing is from the nearest edge of its base, in
    metres.
    """

    thing: HasRootBody
    """
    The thing.
    """

    base_height: float = 0.005
    """
    Up to which height above its lowest point its shape counts as its base, in metres.
    """

    def __call__(self) -> float:
        body = self.thing.root
        if not (body.has_collision() and IsUpright(thing=body).said):
            return NOT_KNOWN
        mesh = body.combined_mesh
        corners = np.asarray(mesh.vertices)
        lowest = corners[:, 2].min()
        base = corners[corners[:, 2] <= lowest + self.base_height][:, :2]
        if np.linalg.matrix_rank(base - base.mean(axis=0)) < base.shape[1]:
            return NOT_KNOWN
        # Each side of the hull is a normal that points outwards, and an offset.
        sides = ConvexHull(base).equations
        distances = -(sides[:, :2] @ mesh.centroid[:2] + sides[:, 2])
        nearest = float(distances.min())
        return nearest if nearest > 0 else NOT_KNOWN


@dataclass(eq=False, kw_only=True)
class HasOpenTop(YesOrNo):
    """
    Whether something is known to be open at the top.

    The digital twin has a class for vessels with a rim, which are open. Of others, such
    as a carton that may be shut, it is only known if somebody noted it.
    """

    thing: HasRootBody
    """
    The thing.
    """

    open_side: str = "top"
    """
    What stands in the note about the opening if it is open there.
    """

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes, no or not known.
        """
        noted = NotedOf(thing=self.thing, name="opening")()
        if noted is not NOT_KNOWN:
            return str(noted) == self.open_side
        return True if isinstance(self.thing, HasRim) else NOT_KNOWN


# %% the system for a world


@dataclass(eq=False, kw_only=True)
class PhysicsInWorld(PhysicsSystem):
    """
    Can also be asked about annotations of the digital twin::

        physics = PhysicsInWorld()
        with PhysicsSystem.in_use.only(physics):
            PressNeededOf(thing=mug)()
    """

    world_facts: WorldFacts | None = None
    """
    Whom to ask about the world.

    Without it, that is the world agent for the world of the thing.
    """

    def describe(self, *, thing: Any) -> Description:
        """
        As :meth:`PhysicsSystem.describe`, also for an annotation or a class of these.

        It is asked about by its class and by the material that somebody noted.
        """
        if isinstance(thing, type) and issubclass(thing, HasRootBody):
            name, *more_general = self._classes_of(annotation_type=thing)
            return Description(
                thing_name=name, sort=name, more_general=tuple(more_general)
            )
        if not isinstance(thing, HasRootBody):
            return super().describe(thing=thing)
        classes = self._classes_of(annotation_type=type(thing))
        words = classes[0]
        material = self._ask_world(
            question=NotedOf(thing=thing, name="material"), thing=thing
        )
        if material is not NOT_KNOWN:
            words = f"{material} {words}"
        questions = {
            TraitName.MEASURED_MASS: KnownMassOf(thing=thing),
            TraitName.FILL_LEVEL: FillLevelOf(thing=thing),
            TraitName.FRICTION_IN_HAND: SlidingFrictionOf(thing=thing),
            TraitName.FRICTION_ON_SURFACE: SlidingFrictionOf(thing=thing),
            TraitName.BASE_RADIUS: BaseRadiusOf(thing=thing),
        }
        answers = {
            trait_name: self._ask_world(question=question, thing=thing)
            for trait_name, question in questions.items()
        }
        measured_traits = {
            trait_name: Trait.from_measurement(
                trait_name=trait_name, measured=answer, origin=Origin.WORLD
            )
            for trait_name, answer in answers.items()
            if not isinstance(answer, NotKnown)
            and trait_name.possible_range.contains(item=answer)
        }
        described = Description(
            thing_name=thing.root.name.name,
            sort=words,
            identity=str(thing.root.name),
            more_general=classes,
            material=None if material is NOT_KNOWN else str(material),
            measured_traits=measured_traits,
        )
        weighed = measured_traits | self._observed_traits.get(described.key, {})
        if TraitName.MEASURED_MASS in weighed:
            return described
        # A density only tells what it should weigh, so what was weighed counts more.
        worked_out = self._mass_by_density(thing=thing)
        return replace(described, measured_traits=measured_traits | worked_out)

    @staticmethod
    def _classes_of(*, annotation_type: type[HasRootBody]) -> tuple[str, ...]:
        """
        :return: The names of its class and of those that it is derived from, the
            closest first.
        """
        return tuple(
            each.__name__
            for each in annotation_type.__mro__
            if issubclass(each, HasRootBody)
        )

    def _mass_by_density(self, *, thing: HasRootBody) -> dict[TraitName, Trait]:
        """
        :return: The range of its mass, if the density of its material is known.
        """
        masses = self._ask_world(question=MassByDensityOf(thing=thing), thing=thing)
        if isinstance(masses, NotKnown):
            return {}
        mass = Trait(
            trait_name=TraitName.MEASURED_MASS, value=masses, origin=Origin.WORLD
        )
        return {TraitName.MEASURED_MASS: mass}

    def _ask_world(self, *, question: ValueOf, thing: HasRootBody) -> Any:
        """
        :return: What the world says now.
        """
        facts = self.world_facts or agent_for(thing.root._world)
        return facts.ask(question, asked_by="physics").holds


PhysicsSystem.in_use.use_otherwise(PhysicsInWorld)
