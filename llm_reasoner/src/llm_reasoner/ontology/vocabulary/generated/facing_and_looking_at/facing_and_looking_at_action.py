"""
Action-specific entry ontology for facing and looking at descriptions.

Reuses the composite-actions FacingAndLookingAtDescription and FacingAndLookingAt action
kind. States the steps a facing and looking at is carried out by, each a plan carrying
out a task of its own, the order they are taken in, and names the face and look at
action of coraplex as a plan defining the facing and looking at kind; the rest of the
profile is world-independent. Generated from ``facing-and-looking-at-action.ttl`` by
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
class FacingAndLookingAtFacingStep(composite_actions.CompositeActionStep):
    """
    The turn of the robot's base towards the target.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/facing-and-looking-at-action.owl#FacingAndLookingAtFacingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/mobility-navigation.owl#FacingTarget",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/facing-and-looking-at-action.owl#FacingAndLookingAtLookingStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasFaceAt"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/facing-and-looking-at-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class FacingAndLookingAtLookingStep(composite_actions.CompositeActionStep):
    """
    The look of the camera at the target, once the base faces it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/facing-and-looking-at-action.owl#FacingAndLookingAtLookingStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/perception-attention.owl#DirectingAttention",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasLookAt"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/facing-and-looking-at-action.owl",
                ),
            ),
        )
