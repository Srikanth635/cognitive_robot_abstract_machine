"""
Action-specific entry ontology for carrying descriptions.

Reuses the composite-actions CarryingDescription and Carrying action kind. States the
steps a carrying is carried out by, each a plan carrying out a task of its own, the
order they are taken in, the roles it names and the quantities every carrying
description gives, and names the carry action of coraplex as a plan defining the
carrying kind; the rest of the profile is world-independent. Generated from ``carrying-
action.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate
rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.compositions import composite_actions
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
class CarryingManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a carrying: an arm holding an object that is to keep upright
    during the drive.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/carrying-action.owl#CarryingManipulatorRole",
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
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasHoldingArms"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/carrying-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class CarryingNavigatingStep(composite_actions.CompositeActionStep):
    """
    The drive of the robot's base to the pose the held objects are carried to.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/carrying-action.owl#CarryingNavigatingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/mobility-navigation.owl#Navigating",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasNavigate"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/carrying-action.owl",
                ),
            ),
        )
