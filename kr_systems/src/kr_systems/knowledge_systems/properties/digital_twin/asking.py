"""
The queries of the property system together with the semantic digital twin: its annotations can stand wherever a kind of thing can, next to its
own predicates, and what the world says of them counts more than what is usual::

    apple = variable(Apple, world.semantic_annotations)          # the Apple of the semantic digital twin
    entity(apple).where(ColourOf(thing=apple) == "green", not_(IsFragile(thing=apple)))
"""

from __future__ import annotations

import typing

from krrood.patterns.called_positionally import called_positionally
from kr_systems import Finding, Step
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import SemanticAnnotation, World

from kr_systems.knowledge_systems import properties as property_system
from kr_systems.knowledge_systems.properties import NOT_KNOWN, Action, Substance, Thing
from kr_systems.knowledge_systems.properties.advice import Advice
from kr_systems.knowledge_systems.properties.asking import use_otherwise
from kr_systems.knowledge_systems.properties.things import GENERAL
from kr_systems.knowledge_systems.properties.values import NotKnown

from kr_systems.knowledge_systems.properties.digital_twin.reading import NOT_ASKED_ABOUT, PARTS, SAME, can_be_asked_about, hint_for, kind_of, said_of


class Properties(property_system.Properties):
    """What is usual of things, and what a world says of those that are in it."""

    def _recognise(self, thing: typing.Any) -> Thing:
        """What is known of an annotation as it is in its world, or of what is usual for a class of these."""
        if isinstance(thing, type) and issubclass(thing, SemanticAnnotation):
            kind = self._kind_for(thing)
            return self._of_kind(kind) if kind else NOT_KNOWN
        if not isinstance(thing, SemanticAnnotation):
            return super()._recognise(thing)
        kind = self._kind_for(type(thing)) if isinstance(thing, HasRootBody) else None
        if kind is None:
            return NOT_KNOWN
        contents = None
        if issubclass(kind, Substance):  # a body is what that is kept in
            contents, kind = self._of_kind(kind), kind.usual_vessel
        said = said_of(thing, kind)
        if made_of := said.get("material"):
            self._learn_material(made_of)
        return kind(
            name=str(thing.name.name), full_name=str(thing.name), annotation=thing, contents=contents,
            further_materials=self._materials, **said,
        )  # fmt: skip

    def _kind_for(self, annotation: type[SemanticAnnotation]) -> type[Thing] | None:
        """
        The closest kind that is known, without those that a model took for something that the digital twin rules out.  If it is only a general one,
        such as Vessel for a vase, a model is asked if there is one.
        """
        hint = hint_for(annotation)
        fitting = [kind for kind in self._things if kind.sort_said_by is None or issubclass(kind, hint.sorts)]
        kind = kind_of(annotation, fitting)
        if (kind is None or kind in GENERAL) and can_be_asked_about(annotation):
            return self._learn(annotation.__name__, hint) or kind
        return kind

    def _name_of(self, *, thing: typing.Any) -> str:
        """As :meth:`~kr_systems.knowledge_systems.properties.asking.Properties._name_of`, and for something in a world what tells it from others there."""
        return str(thing.name) if isinstance(thing, SemanticAnnotation) else super()._name_of(thing=thing)

    def _kind_name_of(self, *, thing: typing.Any) -> str:
        """
        As :meth:`~kr_systems.knowledge_systems.properties.asking.Properties._kind_name_of`, by the name that an annotation has here.
        """
        kind = thing if isinstance(thing, type) else type(thing)
        return SAME[kind] if kind in SAME else super()._kind_name_of(thing=thing)

    def _look(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        """As :meth:`~kr_systems.knowledge_systems.properties.asking.Properties._look`, also for something of an unknown kind."""
        found = super()._look(thing=thing, property_name=property_name)
        is_of_no_kind = isinstance(thing, HasRootBody) and not isinstance(thing, type) and self._known_or_none(thing=thing) is None
        if found is not None or not is_of_no_kind:
            return found
        seen = Thing(name=str(thing.name.name), full_name=str(thing.name), annotation=thing, **said_of(thing, Thing))
        said = seen.details(property_name)
        return self._finding(thing=thing, said=said, step=Step.LOOKED) if said.is_known else None

    @called_positionally
    def advice(self, action: typing.Any, **things: typing.Any) -> list[Advice]:
        """As :meth:`~kr_systems.knowledge_systems.properties.asking.Properties.advice`, and for what is no kind of thing here it says what nobody knows."""
        return super().advice(action, **{role: self._thing_or_blank(thing=thing) for role, thing in things.items()})

    def _thing_or_blank(self, *, thing: typing.Any) -> Thing | NotKnown:
        """What is known of something, or for an annotation that is no kind of thing here, a thing of which nothing is known."""
        found = self.of(thing)
        if isinstance(found, NotKnown) and isinstance(thing, HasRootBody) and not isinstance(thing, NOT_ASKED_ABOUT):
            return Thing(name=str(thing.name.name), annotation=thing)
        return found

    def in_world(self, world: World) -> PropertiesInWorld:
        """
        Everything in a world of which something is known, as it is at this moment::

            here = properties.in_world(world)
            thing = variable(Thing, here.stored)
            entity(thing.annotation).where(thing.fragile == True)
        """
        return PropertiesInWorld(self, world)


use_otherwise(Properties)


class PropertiesInWorld:
    """The things of one world, with what it says of them and what is usual of the rest."""

    def __init__(self, properties: Properties, world: World):
        self._things = [
            thing
            for each in world.semantic_annotations
            if isinstance(each, HasRootBody) and not isinstance(each, PARTS)
            if isinstance(thing := properties.of(each), Thing)
        ]
        self._actions = [each for each in properties.stored if isinstance(each, Action)]

    @property
    def stored(self) -> list[Thing | Action]:
        """The things that are there, and the actions, as the domain of a variable."""
        return [*self._things, *self._actions]
