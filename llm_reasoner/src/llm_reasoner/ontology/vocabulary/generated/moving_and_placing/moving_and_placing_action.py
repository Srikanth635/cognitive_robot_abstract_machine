"""
Action-specific entry ontology for moving and placing descriptions.

Reuses the composite-actions MovingAndPlacingDescription and MovingAndPlacing action
kind. States the steps a moving and placing is carried out by, each a plan carrying out
a task of its own, the order they are taken in, and names the move and place action of
coraplex as a plan defining the moving and placing kind; the rest of the profile is
world-independent. Generated from ``moving-and-placing-action.ttl`` by ``python -m
llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.compositions import composite_actions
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
class MovingAndPlacingCarryingStep(composite_actions.CompositeActionStep):
    """
    The carry of the held object, upright, to where the robot stands to place it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl#MovingAndPlacingCarryingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#Carrying",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl#MovingAndPlacingFacingAndLookingAtStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasCarry"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class MovingAndPlacingFacingAndLookingAtStep(composite_actions.CompositeActionStep):
    """
    The turn towards the target and the look at it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl#MovingAndPlacingFacingAndLookingAtStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#FacingAndLookingAt",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl#MovingAndPlacingPlacingStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasFaceAndLookAt"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class MovingAndPlacingPlacingStep(composite_actions.CompositeActionStep):
    """
    The placing of the object at the target from where the robot stands.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl#MovingAndPlacingPlacingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#Placing",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPlace"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-placing-action.owl",
                ),
            ),
        )
