"""
Action-specific entry ontology for picking and placing descriptions.

Reuses the composite-actions PickingAndPlacingDescription and PickingAndPlacing action
kind. States the steps a picking and placing is carried out by, each a plan carrying out
a task of its own, the order they are taken in, and names the pick and place action of
coraplex as a plan defining the picking and placing kind; the rest of the profile is
world-independent. Generated from ``picking-and-placing-action.ttl`` by ``python -m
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
class PickingAndPlacingPickingUpStep(composite_actions.CompositeActionStep):
    """
    The pick up of the object, the base staying where it is.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/picking-and-placing-action.owl#PickingAndPlacingPickingUpStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#PickingUp",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/picking-and-placing-action.owl#PickingAndPlacingPlacingStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPickUp"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/picking-and-placing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class PickingAndPlacingPlacingStep(composite_actions.CompositeActionStep):
    """
    The placing of the object, the base staying where it is.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/picking-and-placing-action.owl#PickingAndPlacingPlacingStep",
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/picking-and-placing-action.owl",
                ),
            ),
        )
