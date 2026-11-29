"""


Generated from ``model-contracts.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.structure import conditions_outcomes
from llm_reasoner.ontology.vocabulary.generated.physics_control import physical_models
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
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
class AdditiveEquationContract(action_description_core.ActionComponent):
    """
    A bounded scalar additive equation: result equals signed sum of terms. No general equation parser or physical validity inference.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#AdditiveEquationContract",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/model-contracts.owl#equation",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelEquation"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/model-contracts.owl#hasTerm",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/model-contracts.owl#EquationTerm"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/model-contracts.owl#resultParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/model-contracts.owl#scope",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    equation: physical_models.ModelEquation | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#equation",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelEquation",
        ).as_dict(),
    )
    """
    Equation
    """

    has_term: list[EquationTerm] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#hasTerm",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/model-contracts.owl#EquationTerm",
        ).as_dict(),
    )
    """
    Has term
    """

    result_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#resultParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Result parameter
    """

    scope: action_description_core.ApplicabilitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#scope",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
        ).as_dict(),
    )
    """
    Scope
    """


@dataclass(eq=False, kw_only=True)
class EquationTerm(action_description_core.ActionComponent):
    """
    One signed scalar term in a bounded additive equation.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#EquationTerm",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/model-contracts.owl#coefficient",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#decimal"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/model-contracts.owl#termParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    coefficient: float | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#coefficient",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#decimal",
        ).as_dict(),
    )
    """
    Coefficient
    """

    term_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#termParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Term parameter
    """


@dataclass(eq=False, kw_only=True)
class QuantityContract(action_description_core.ActionComponent):
    """
    Explicit dimension vector and exact unit identifier for a scalar parameter. SI basis order: length,mass,time,current,temperature,amount,luminous intensity.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#QuantityContract",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#unitIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#parameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/model-contracts.owl#dimensionVector",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    unit_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#unitIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    Unit identifier. No implicit conversion.
    """

    parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#parameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Referenced parameter specification.
    """

    dimension_vector: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/model-contracts.owl#dimensionVector",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Dimension vector
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class EquationProperty(ObjectPropertyDescriptor):
    """
    Equation
    """


@dataclass(kw_only=True, eq=False)
class HasTermProperty(ObjectPropertyDescriptor):
    """
    Has term
    """


@dataclass(kw_only=True, eq=False)
class ResultParameterProperty(ObjectPropertyDescriptor):
    """
    Result parameter
    """


@dataclass(kw_only=True, eq=False)
class ScopeProperty(ObjectPropertyDescriptor):
    """
    Scope
    """


@dataclass(kw_only=True, eq=False)
class TermParameterProperty(ObjectPropertyDescriptor):
    """
    Term parameter
    """


# %% descriptor attachments

QuantityContract.parameter = conditions_outcomes.ParameterProperty(
    domain=QuantityContract, field_name="parameter"
)
AdditiveEquationContract.equation = EquationProperty(
    domain=AdditiveEquationContract, field_name="equation"
)
AdditiveEquationContract.has_term = HasTermProperty(
    domain=AdditiveEquationContract, field_name="has_term"
)
AdditiveEquationContract.result_parameter = ResultParameterProperty(
    domain=AdditiveEquationContract, field_name="result_parameter"
)
AdditiveEquationContract.scope = ScopeProperty(
    domain=AdditiveEquationContract, field_name="scope"
)
EquationTerm.term_parameter = TermParameterProperty(
    domain=EquationTerm, field_name="term_parameter"
)
