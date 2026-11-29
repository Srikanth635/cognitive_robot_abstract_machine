"""
Action-specific entry ontology for comprehensive pouring descriptions.

Reuses the existing material-transfer PouringDescription and Pouring action kind. States
which parts and which named quantities every pouring description gives, and the origin
each quantity must have. Pickup and tool contact stay optional. It also names the
pouring action of coraplex as a plan step defining the pouring kind; the rest of the
profile is world-independent. Generated from ``pouring-action.ttl`` by ``python -m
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
class PouringDestinationRole(participants_relations.DestinationRole):
    """
    The destination of a pouring: the container the material is poured into.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/pouring-action.owl#PouringDestinationRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#Body"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTargetContainer"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class PouringManipulatorRole(participants_relations.ManipulatorRole):
    """
    The manipulator of a pouring: the arm holding and tilting the source.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/pouring-action.owl#PouringManipulatorRole",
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class PouringSourceRole(participants_relations.SourceRole):
    """
    The source of a pouring: the held container the material is poured from.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/pouring-action.owl#PouringSourceRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#Tool"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasSourceContainer"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/pouring-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class PouringThemeRole(participants_relations.ThemeRole):
    """
    The theme of a pouring: the portion of liquid that is poured.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/pouring-action.owl#PouringThemeRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#LiquidPortion"
                    ),
                ),
            ),
            definition=None,
        )
