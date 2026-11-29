"""
Action-specific entry ontology for positioning to reach descriptions.

Reuses the mobility-navigation ReachPositioningDescription and PositioningToReach action
kind. States the roles a positioning to reach names, the regions it is given and the
quantities every positioning to reach description gives, and names the move to reach
action of coraplex as a plan step defining the positioning to reach kind; the rest of
the profile is world-independent. Generated from ``positioning-to-reach-action.ttl`` by
``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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
class PositioningToReachGraspFrame(DescriptionEntity):
    """
    The grasp frame the end effector is to reach from where the robot's base is brought.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl#PositioningToReachGraspFrame",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/krrood_spatial_math#Pose"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasReferenceTGrasp"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class PositioningToReachManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a positioning to reach: the end effector that is to reach the
    grasp frame.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl#PositioningToReachManipulatorRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#EndEffector"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasEndEffector"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/positioning-to-reach-action.owl",
                ),
            ),
        )
