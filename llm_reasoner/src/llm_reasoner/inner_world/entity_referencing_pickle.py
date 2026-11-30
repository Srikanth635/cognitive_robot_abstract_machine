"""
Objects that refer to entities of a world, written out to be read in another process
against a world rebuilt with the same ids.
"""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass
from uuid import UUID

import casadi
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import WorldEntityWithID
from typing_extensions import Any, Self

from llm_reasoner.inner_world.exceptions import ReferencedEntityMissing


# %% the pickle
@dataclass(frozen=True, kw_only=True)
class EntityReferencingPickle:
    """
    A pickled object whose world entities are referred to by their ids, so that it is
    read back referring to the entities of the world it is read against.
    """

    data: bytes
    """
    The pickled object.
    """

    @classmethod
    def from_object(cls, *, written: Any) -> Self:
        """
        :param written: The object to write, such as the actions of a plan.
        :return: The object pickled, each world entity in it written as its id.
        """
        buffer = io.BytesIO()
        pickler = pickle.Pickler(buffer)
        pickler.persistent_id = cls._entity_id
        with casadi.global_pickle_context():
            pickler.dump(written)
        return cls(data=buffer.getvalue())

    def to_object(self, *, world: World) -> Any:
        """
        :param world: The world whose entities the object is to refer to.
        :return: The object read back, referring to the entities of the world with the
            ids it was written with.
        :raises ReferencedEntityMissing: If the world holds no entity with one of the
            ids.
        """
        unpickler = pickle.Unpickler(io.BytesIO(self.data))
        unpickler.persistent_load = lambda entity_id: self._entity_of(
            world=world, entity_id=entity_id
        )
        with casadi.global_unpickle_context():
            return unpickler.load()

    @staticmethod
    @called_positionally
    def _entity_id(written: Any) -> UUID | None:
        """
        :return: The id a world entity is written as; ``None`` for anything else, which
            is pickled as it is.
        """
        if isinstance(written, WorldEntityWithID):
            return written.id
        return None

    @staticmethod
    def _entity_of(*, world: World, entity_id: UUID) -> WorldEntityWithID:
        """
        :return: The entity of the world with the id.
        :raises ReferencedEntityMissing: If the world holds no entity with the id.
        """
        entity = world.find_world_entity_with_id(entity_id)
        if entity is None:
            raise ReferencedEntityMissing(entity_id=entity_id)
        return entity
