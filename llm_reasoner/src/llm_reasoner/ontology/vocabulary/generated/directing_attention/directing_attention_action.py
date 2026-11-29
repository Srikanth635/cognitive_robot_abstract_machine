"""
Action-specific entry ontology for directing attention descriptions.

Reuses the perception-attention AttentionDescription and DirectingAttention action kind.
States the roles a directing attention names, the regions it is given and the quantities
every directing attention description gives, and names the look at action of coraplex as
a plan step defining the directing attention kind; the rest of the profile is world-
independent. Generated from ``directing-attention-action.ttl`` by ``python -m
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
class DirectingAttentionInstrumentRole(participants_relations.InstrumentRole):
    """
    The instrument of a directing attention: the camera that is to look at the target.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/directing-attention-action.owl#DirectingAttentionInstrumentRole",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#classifies",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/semantic_digital_twin#Camera"
                    ),
                ),
            ),
            definition=None,
            field_links=(
                FieldLink(
                    kind=FieldLinkKind.FILLED_BY_VALUE,
                    field=ExecutedActionField(
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasCamera"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/directing-attention-action.owl",
                ),
            ),
        )


@dataclass(eq=False, kw_only=True)
class DirectingAttentionTargetPose(DescriptionEntity):
    """
    The pose the camera is to look at.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/directing-attention-action.owl#DirectingAttentionTargetPose",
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
                        iri="https://cram2.github.io/cognitive_robot_abstract_machine/ontology/coraplex#hasTarget"
                    ),
                    stating_ontology_iri="http://aicor.knowledge/ontologies/directing-attention-action.owl",
                ),
            ),
        )
