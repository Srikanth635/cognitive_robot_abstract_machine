"""
Action-specific entry ontology for closing descriptions.

Reuses the articulated-mechanisms ClosingDescription and ClosingMechanism action kind.
States the roles a closing names, the regions it is given and the quantities every
closing description gives, and names the close action of coraplex as a plan step
defining the closing kind; the rest of the profile is world-independent. Generated from
``closing-action.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``.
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
class ClosingInstrumentRole(participants_relations.InstrumentRole):
    """
    The instrument of a closing: the handle the container is moved by, which offers the
    grasp the closing is given.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/closing-action.owl#ClosingInstrumentRole",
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class ClosingManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a closing: the arm whose gripper holds the handle.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/closing-action.owl#ClosingManipulatorRole",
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class ClosingThemeRole(participants_relations.ThemeRole):
    """
    The theme of a closing: the connection the container moves along.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/closing-action.owl#ClosingThemeRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#ActiveConnection1DOF"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasMechanism"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/closing-action.owl",
                ),
            ),
        )
