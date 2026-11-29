"""
Action-specific entry ontology for searching descriptions.

Reuses the perception-attention SearchDescription and Searching action kind. States the
steps a searching is carried out by, each a plan carrying out a task of its own, the
order they are taken in, and names the search action of coraplex as a plan defining the
searching kind; the rest of the profile is world-independent. Generated from
``searching-action.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``.
Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.compositions import composite_actions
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
class SearchingLookingAndDetectingStep(composite_actions.CompositeActionStep):
    """
    A look tried, after the drive, to detect the object; the looks are tried in turn
    until one detects it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/searching-action.owl#SearchingLookingAndDetectingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#LookingAndDetecting",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasLooks"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/searching-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class SearchingNavigatingStep(composite_actions.CompositeActionStep):
    """
    The drive to where the object may be seen from.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/searching-action.owl#SearchingNavigatingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/mobility-navigation.owl#Navigating",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/searching-action.owl#SearchingLookingAndDetectingStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasNavigate"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/searching-action.owl",
                ),
            ),
        )
