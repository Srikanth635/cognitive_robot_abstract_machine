"""
Entry ontology for joint repositioning descriptions: their role and quantities, and
coraplex's move torso action as a plan step defining their kind.

Generated from ``joint-repositioning-action.ttl`` by ``python -m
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
class JointRepositioningManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a joint repositioning: the torso whose joints are moved, which
    coraplex takes from the robot.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/joint-repositioning-action.owl#JointRepositioningManipulatorRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#Torso"
                    ),
                ),
            ),
            definition=None,
        )
