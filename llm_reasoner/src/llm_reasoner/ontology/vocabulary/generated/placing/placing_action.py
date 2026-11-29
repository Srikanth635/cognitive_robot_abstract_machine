"""
Action-specific entry ontology for placement descriptions.

Reuses the object-manipulation PlacementDescription and Placing action kind. States the
roles a placement names, the pose it places its object at and the quantities every
placement description gives, and names the place action of coraplex as a plan step
defining the placement kind; the rest of the profile is world-independent. Generated
from ``placing-action.ttl`` by ``python -m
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
class PlacementManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a placement: the arm holding the object, which coraplex finds
    from the object held.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/placing-action.owl#PlacementManipulatorRole",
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
        )


@dataclass(eq=False, kw_only=True)
class PlacementTargetPose(DescriptionEntity):
    """
    The pose a placement puts the held object at.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/placing-action.owl#PlacementTargetPose",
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
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTargetLocation"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class PlacementThemeRole(participants_relations.ThemeRole):
    """
    The theme of a placement: the held object that is placed.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/placing-action.owl#PlacementThemeRole",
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
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasObjectDesignator"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/placing-action.owl",
                ),
            ),
        )
