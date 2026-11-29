"""
Action-specific entry ontology for Cartesian positioning descriptions.

Reuses the robot-motion CartesianMotionDescription and CartesianPositioning action kind.
States the role a Cartesian positioning names, the goal it moves toward, and names the
move manipulator action of coraplex as a plan step defining the Cartesian positioning
kind; the rest of the profile is world-independent. Generated from ``cartesian-
positioning-action.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``.
Regenerate rather than edit.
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
class CartesianPositioningManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a Cartesian positioning: the end effector brought to the target
    pose.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl#CartesianPositioningManipulatorRole",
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class CartesianTargetPose(DescriptionEntity):
    """
    The pose the end effector is brought to.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl#CartesianTargetPose",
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
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTargetPose"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/cartesian-positioning-action.owl",
                ),
            ),
        )
