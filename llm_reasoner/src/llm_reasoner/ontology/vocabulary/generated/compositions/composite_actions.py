"""
The kinds of action carried out by carrying out actions of other kinds as steps: each
kind has the kinds of its steps as parts.

Which plan carries out which step, and in which order, is stated by the profile of each
composite action. An activity, such as clearing the table, is described by its goal and
its steps, each a plan of a kind the robot has an action for, in one order. Generated
from ``composite-actions.ttl`` by ``python -m
llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
from llm_reasoner.ontology.vocabulary.terms import (
    ClassTerm,
    ComplementOf,
    ConceptReference,
    DescriptionEntity,
    EnumeratedClass,
    ExecutedActionClass,
    ExecutedActionField,
    ExternalIndividual,
    FieldExclusion,
    FieldLink,
    FieldLinkKind,
    IntersectionOf,
    NamedClass,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% classes


@dataclass(eq=False, kw_only=True)
class CompositeActionDescription(action_description_core.ActionDescription):
    """
    Describes an action carried out by carrying out actions of other kinds as its steps.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#CompositeActionDescription",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ActivityDescription(CompositeActionDescription):
    """
    Describes an activity named in the caller's words, such as clearing the table, by
    the states its goal brings about and the steps carrying it out, each directly
    preceding the next.

    No kind of action is declared for an activity.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#ActivityDescription",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Workflow",
            ),
            restrictions=(),
            definition=None,
        )

    has_step: list[ActivityStep] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#hasStep",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/composite-actions.owl#ActivityStep",
        ).as_dict(),
    )
    """
    A step the activity is carried out by; the steps' order is stated by which step
    directly precedes which.
    """


@dataclass(eq=False, kw_only=True)
class ActivityStep(action_description_core.ActionDescription):
    """
    A plan carrying out one kind of action within an activity, naming the things it acts
    on in the roles of that kind.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#ActivityStep",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Plan",
            ),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class CarryingDescription(CompositeActionDescription):
    """
    Describes driving with held objects kept upright and the other arms parked.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#CarryingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#Carrying",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameter",
                    quantifier=Quantifier.SOME,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasParameterDefinition",
                        quantifier=Quantifier.VALUE,
                        value="http://aicor.knowledge/ontologies/composite-actions.owl#UprightTolerance",
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasRoleSpecification",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#specifiesRole",
                        quantifier=Quantifier.ONLY,
                        filler=UnionOf(
                            operands=(
                                ComplementOf(
                                    operand=NamedClass(
                                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#ManipulatorRole"
                                    )
                                ),
                                NamedClass(
                                    iri="http://aicor.knowledge/ontologies/carrying-action.owl#CarryingManipulatorRole"
                                ),
                            )
                        ),
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class CompositeActionStep(DescriptionEntity):
    """
    A plan carrying out one step of a composite action, defining the task of that step.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#CompositeActionStep",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Plan",
            ),
            restrictions=(),
            definition=None,
        )

    directly_precedes: list[CompositeActionStep] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/composite-actions.owl#CompositeActionStep",
        ).as_dict(),
    )
    """
    The linked ontology property http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes.
    """


@dataclass(eq=False, kw_only=True)
class FacingAndLookingAtDescription(CompositeActionDescription):
    """
    Describes turning the robot's base towards a target and then looking at it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#FacingAndLookingAtDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#FacingAndLookingAt",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class LookingAndDetectingDescription(CompositeActionDescription):
    """
    Describes looking at a place and then detecting an object there.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#LookingAndDetectingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#LookingAndDetecting",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MovingAndOpeningDescription(CompositeActionDescription):
    """
    Describes driving to a container, facing its handle and opening it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndOpeningDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndOpening",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MovingAndPickingUpDescription(CompositeActionDescription):
    """
    Describes driving to an object, facing it and picking it up.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPickingUpDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPickingUp",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MovingAndPlacingDescription(CompositeActionDescription):
    """
    Describes carrying a held object to a target, facing the target and placing the
    object there.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPlacingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPlacing",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PickingAndPlacingDescription(CompositeActionDescription):
    """
    Describes picking an object up and placing it within reach, the robot's base staying
    where it is.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#PickingAndPlacingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#PickingAndPlacing",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class TransportingDescription(CompositeActionDescription):
    """
    Describes moving an object from where it is to a target, the robot driving as
    needed.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/composite-actions.owl#TransportingDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasActionKind",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#Transporting",
                ),
            ),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class HasStepProperty(action_description_core.HasSubActionDescriptionProperty):
    """
    A step the activity is carried out by; the steps' order is stated by which step
    directly precedes which.
    """


@dataclass(kw_only=True, eq=False)
class DirectlyPrecedesProperty(ObjectPropertyDescriptor):
    """
    The linked ontology property http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes.
    """


# %% descriptor attachments

ActivityDescription.has_step = HasStepProperty(
    domain=ActivityDescription, field_name="has_step"
)
CompositeActionStep.directly_precedes = DirectlyPrecedesProperty(
    domain=CompositeActionStep, field_name="directly_precedes"
)
