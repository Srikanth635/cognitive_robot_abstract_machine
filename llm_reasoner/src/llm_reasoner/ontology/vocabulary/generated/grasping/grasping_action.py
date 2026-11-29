"""
Action-specific entry ontology for grasp acquisition descriptions.

Reuses the object-manipulation GraspAcquisitionDescription and GraspAcquisition action
kind. States the roles a grasp acquisition names and the quantities every grasp
acquisition description gives, and names the grasping action of coraplex as a plan step
defining the grasp acquisition kind; the rest of the profile is world-independent.
Generated from ``grasping-action.ttl`` by ``python -m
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
class GraspAcquisitionManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a grasp acquisition: the arm closing its gripper on the object.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/grasping-action.owl#GraspAcquisitionManipulatorRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#Arm"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasArm"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class GraspAcquisitionThemeRole(participants_relations.ThemeRole):
    """
    The theme of a grasp acquisition: the object grasped, which offers the grasp the
    grasp acquisition is given.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/grasping-action.owl#GraspAcquisitionThemeRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#HasGraspCandidates"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_OBJECT,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasGrasp"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/grasping-action.owl",
                ),
            ),
        )
