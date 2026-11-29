"""
Action-specific entry ontology for transporting descriptions.

Reuses the composite-actions TransportingDescription and Transporting action kind.
States the steps a transporting is carried out by, each a plan carrying out a task of
its own, the order they are taken in, and names the transport action of coraplex as a
plan defining the transporting kind; the rest of the profile is world-independent.
Generated from ``transporting-action.ttl`` by ``python -m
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
class TransportingMovingAndPickingUpStep(composite_actions.CompositeActionStep):
    """
    The move to the object and its pick up.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/transporting-action.owl#TransportingMovingAndPickingUpStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPickingUp",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/transporting-action.owl#TransportingMovingAndPlacingStep"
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/transporting-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class TransportingMovingAndPlacingStep(composite_actions.CompositeActionStep):
    """
    The move to the target and the placing of the object there.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/transporting-action.owl#TransportingMovingAndPlacingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#MovingAndPlacing",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasPlace"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/transporting-action.owl",
                ),
            ),
        )
