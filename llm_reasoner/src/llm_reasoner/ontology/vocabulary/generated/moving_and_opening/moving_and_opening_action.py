"""
Action-specific entry ontology for moving and opening descriptions.

Reuses the composite-actions MovingAndOpeningDescription and MovingAndOpening action
kind. States the steps a moving and opening is carried out by, each a plan carrying out
a task of its own, the order they are taken in, and names the move and open action of
coraplex as a plan defining the moving and opening kind; the rest of the profile is
world-independent. Generated from ``moving-and-opening-action.ttl`` by ``python -m
llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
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
class MovingAndOpeningFacingAndLookingAtStep(composite_actions.CompositeActionStep):
    """
    The turn towards the handle and the look at it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl#MovingAndOpeningFacingAndLookingAtStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/composite-actions.owl#FacingAndLookingAt",
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#directlyPrecedes",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl#MovingAndOpeningOpeningStep"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasFaceAndLookAt"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class MovingAndOpeningNavigatingStep(composite_actions.CompositeActionStep):
    """
    The drive to where the robot stands to open the container.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl#MovingAndOpeningNavigatingStep",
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
                        iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl#MovingAndOpeningFacingAndLookingAtStep"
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
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class MovingAndOpeningOpeningStep(composite_actions.CompositeActionStep):
    """
    The opening of the container by its handle.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl#MovingAndOpeningOpeningStep",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#definesTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpeningMechanism",
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasOpenContainer"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/moving-and-opening-action.owl",
                ),
            ),
        )
