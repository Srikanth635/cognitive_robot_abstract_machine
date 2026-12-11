"""
A slice of a description: one view of an action a language model writes in one asking,
given as the fields of the description it fills and the classes it may state.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import TYPE_CHECKING

from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity

if TYPE_CHECKING:
    from llm_reasoner.general_knowledge.description.slice_judge import FragmentCheck


# %% slices
@dataclass(frozen=True, kw_only=True)
class SlicePart:
    """
    One field of a description a slice fills, with what it has to hold afterwards.
    """

    description_field: str
    """
    The name of the field of the description.
    """

    required_classes: tuple[type[DescriptionEntity], ...]
    """
    The generated classes the field has to hold a fragment of each of; fragments of
    these classes are what the slice puts into the field.
    """


@dataclass(frozen=True, kw_only=True)
class ExtendedFields:
    """
    The fields a slice may give the fragments of one class the description holds
    already, such as the conditions of its phases.
    """

    fragment_class: type[DescriptionEntity]
    """
    The generated class of the fragments extended.
    """

    field_names: tuple[str, ...]
    """
    The names of the fields the slice may give them, where they hold nothing yet.
    """


@dataclass(frozen=True, kw_only=True)
class DescriptionSlice:
    """
    One view of an action, written in one asking.
    """

    name: StrEnum
    """
    What the slice is called.
    """

    brief: str
    """
    What the view is and what stating it means, as the model is told.
    """

    parts: tuple[SlicePart, ...]
    """
    The fields of the description the slice fills.
    """

    stated_classes: tuple[type[DescriptionEntity], ...]
    """
    Every generated class the model may state fragments of; a field holding fragments of
    any other class is left out of what the model is shown.
    """

    extended_fields: tuple[ExtendedFields, ...] = ()
    """
    The fields of fragments the description holds already that the slice may give.
    """

    left_out_fields: tuple[str, ...] = ()
    """
    The names of fields the model is not shown, so that a view stays about its own
    parts; a class whose ontology class requires such a field is still shown it.
    """

    may_state_nothing: bool = False
    """
    Whether a statement may leave out the classes the parts require, as a slice stating
    only what changes does where nothing changes.
    """

    further_checks: tuple[FragmentCheck, ...] = ()
    """
    What the fragments a model states for the slice have to pass beyond the ontologies'
    rules.
    """
