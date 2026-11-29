"""
Action-specific entry ontology for elevator navigating descriptions.

Reuses the mobility-navigation ElevatorNavigationDescription and Navigating action kind.
States the roles a elevator navigating names, the regions it is given and the quantities
every elevator navigating description gives, and names the elevator navigation action of
coraplex as a plan step defining the elevator navigating kind; the rest of the profile
is world-independent. Generated from ``elevator-navigating-action.ttl`` by ``python -m
llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.structure import participants_relations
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
class ElevatorNavigatingDestinationRole(participants_relations.DestinationRole):
    """
    The destination of an elevator navigating: the level of the building the robot is to
    end up on.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl#ElevatorNavigatingDestinationRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#Level"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTargetFloor"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class ElevatorNavigatingInstrumentRole(participants_relations.InstrumentRole):
    """
    The instrument of an elevator navigating: the elevator the robot rides.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl#ElevatorNavigatingInstrumentRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#Elevator"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasElevator"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/elevator-navigating-action.owl",
                ),
            ),
        )
