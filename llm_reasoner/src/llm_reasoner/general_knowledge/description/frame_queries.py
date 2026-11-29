"""
The predefined queries over the frame of a stereotype, each asked in the entity query
language: the slots, what each stands for, which have to be filled, and which have
something assumed for them when nothing is said.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.factories import an, entity, variable
from typing_extensions import Any

from llm_reasoner.general_knowledge.description.exceptions import ViewNotStated
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
    RoleSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
    SlotOverride,
)
from llm_reasoner.ontology.vocabulary.terms import ConceptReference


# %% the queries
@dataclass(kw_only=True)
class FrameQueries:
    """
    The questions asked of the frame of one stereotype.
    """

    stereotype: ActionStereotype
    """
    The stereotype asked about.
    """

    def frame(self) -> FrameDefinition:
        """
        :return: The frame of the action in general: the one with no parent frame.
        :raises ViewNotStated: When the stereotype states none.
        """
        stated = self._frame()
        return self._the_frame_found(
            found=an(entity(stated).where(stated.parent_frame == None)).evaluate()
        )

    def narrower_frame(self) -> FrameDefinition:
        """
        :return: The frame of the narrower action the stereotype is specialised for:
            the one whose parent is the frame of the action in general.
        :raises ViewNotStated: When the stereotype states none.
        """
        stated = self._frame()
        return self._the_frame_found(
            found=an(
                entity(stated).where(stated.parent_frame == self.frame())
            ).evaluate()
        )

    def override_of(
        self, *, frame: FrameDefinition, slot: SlotDefinition
    ) -> SlotOverride | None:
        """
        :param frame: A frame.
        :param slot: A slot the frame takes over from its parent.
        :return: What the frame changes of the slot, ``None`` where it changes
            nothing.
        """
        found = [
            override
            for override in frame.has_override
            if any(overridden is slot for overridden in override.overrides_slot)
        ]
        return found[0] if found else None

    def assumed_fillers(
        self, *, frame: FrameDefinition, slot: SlotDefinition
    ) -> list[ConceptReference]:
        """
        :param frame: A frame.
        :param slot: A slot of the frame, its own or taken over from its parent.
        :return: The kinds of thing assumed to fill the slot in the frame when
            nothing is said: what the frame's override says, else what the slot
            itself assumes.
        """
        override = self.override_of(frame=frame, slot=slot)
        if override is None:
            return list(slot.default_entity)
        if override.suppress_default:
            return []
        return list(override.replacement_entity) or list(slot.default_entity)

    def _the_frame_found(self, *, found: Any) -> FrameDefinition:
        """
        :param found: The frames a query found.
        :return: The first of them.
        :raises ViewNotStated: When there is none.
        """
        frames = list(found)
        if not frames:
            raise ViewNotStated(
                required_class_name=FrameDefinition.__name__,
                action_class_name=self.stereotype.action_class_name,
            )
        return frames[0]

    def _frame(self) -> Any:
        """
        :return: A variable ranging over the frames of the stereotype.
        """
        return variable(FrameDefinition, domain=self.stereotype.fragments)

    def slots_standing_for_role(
        self, *, role_specification: RoleSpecification
    ) -> list[SlotDefinition]:
        """
        :param role_specification: The specification of a role of the action.
        :return: The slots standing for the role.
        """
        slot = self._slot()
        return list(
            an(
                entity(slot).where(slot.stands_for_role == role_specification)
            ).evaluate()
        )

    def slots_standing_for_quantity(
        self, *, quantity: ParameterDefinition
    ) -> list[SlotDefinition]:
        """
        :param quantity: A quantity of the action.
        :return: The slots standing for the quantity.
        """
        slot = self._slot()
        return list(
            an(
                entity(slot).where(
                    slot.stands_for_parameter.has_parameter_definition == quantity
                )
            ).evaluate()
        )

    def required_slots(self) -> list[SlotDefinition]:
        """
        :return: The slots that have to be filled before the action can be carried
            out.
        """
        slot = self._slot()
        return list(an(entity(slot).where(slot.minimum_count > 0)).evaluate())

    def slots_with_default(self) -> list[SlotDefinition]:
        """
        :return: The slots something is assumed for when nothing is said: what a
            request may leave unsaid.
        """
        return [slot for slot in self.frame().has_slot if slot.default_entity]

    def _slot(self) -> Any:
        """
        :return: A variable ranging over the slots of the stereotype.
        """
        return variable(SlotDefinition, domain=self.stereotype.fragments)
