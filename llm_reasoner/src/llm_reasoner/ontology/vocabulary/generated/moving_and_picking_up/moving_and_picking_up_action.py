"""
Action-specific entry ontology for moving and picking up descriptions.

Reuses the composite-actions MovingAndPickingUpDescription and MovingAndPickingUp action
kind. States the steps a moving and picking up is carried out by, each a plan carrying
out a task of its own, the order they are taken in, and names the move and pick up
action of coraplex as a plan defining the moving and picking up kind; the rest of the
profile is world-independent. Generated from ``moving-and-picking-up-action.ttl`` by
``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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
class MovingAndPickingUpFacingAndLookingAtStep(composite_actions.CompositeActionStep):
    """
    The turn towards the object and the look at it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl#MovingAndPickingUpFacingAndLookingAtStep",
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
                        iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl#MovingAndPickingUpPickingUpStep"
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class MovingAndPickingUpNavigatingStep(composite_actions.CompositeActionStep):
    """
    The drive to where the robot stands to pick the object up.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl#MovingAndPickingUpNavigatingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/mobility-navigation.owl#Navigating",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl#MovingAndPickingUpFacingAndLookingAtStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasNavigate"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class MovingAndPickingUpPickingUpStep(composite_actions.CompositeActionStep):
    """
    The pick up of the object from where the robot stands.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl#MovingAndPickingUpPickingUpStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#PickingUp",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPickUp"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-picking-up-action.owl",
                ),
            ),
        )
