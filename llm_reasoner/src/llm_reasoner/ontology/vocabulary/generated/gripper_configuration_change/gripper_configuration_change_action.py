"""
Action-specific entry ontology for gripper configuration change descriptions.

Reuses the robot-motion GripperConfigurationChangeDescription and
GripperConfigurationChange action kind. States the role a gripper configuration change
names, the goal it moves toward, and names the set gripper action of coraplex as a plan
step defining the gripper configuration change kind; the rest of the profile is world-
independent. Generated from ``gripper-configuration-change-action.ttl`` by ``python -m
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
class GripperConfigurationChangeManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a gripper configuration change: the end effector the target
    configuration configures.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl#GripperConfigurationChangeManipulatorRole",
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
        )


@dataclass(eq=False, kw_only=True)
class GripperTargetConfiguration(DescriptionEntity):
    """
    The configuration the gripper is brought into: its end effector and the joint
    positions to reach.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl#GripperTargetConfiguration",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#GripperConfiguration"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasConfiguration"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/gripper-configuration-change-action.owl",
                ),
            ),
        )
