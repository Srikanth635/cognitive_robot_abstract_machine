"""
Action-specific entry ontology for looking and detecting descriptions.

Reuses the composite-actions LookingAndDetectingDescription and LookingAndDetecting
action kind. States the steps a looking and detecting is carried out by, each a plan
carrying out a task of its own, the order they are taken in, and names the look at and
detect action of coraplex as a plan defining the looking and detecting kind; the rest of
the profile is world-independent. Generated from ``looking-and-detecting-action.ttl`` by
``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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
class LookingAndDetectingDetectingStep(composite_actions.CompositeActionStep):
    """
    The detection of the object once the camera looks at the place.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/looking-and-detecting-action.owl#LookingAndDetectingDetectingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/perception-attention.owl#Detecting",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasDetect"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/looking-and-detecting-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class LookingAndDetectingLookingStep(composite_actions.CompositeActionStep):
    """
    The look of the camera at the place the object is to be detected in.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/looking-and-detecting-action.owl#LookingAndDetectingLookingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/perception-attention.owl#DirectingAttention",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/looking-and-detecting-action.owl#LookingAndDetectingDetectingStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasLookAt"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/looking-and-detecting-action.owl",
                ),
            ),
        )
