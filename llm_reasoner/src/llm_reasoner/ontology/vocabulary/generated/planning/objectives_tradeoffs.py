"""
What an action is carried out to do well: the quantities it makes as small or as large as it can, how those preferences are weighed against one another, which of them can only be had at the expense of another, and the conditions that are never traded off.

Generated from ``objectives-tradeoffs.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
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
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% value partitions


class AggregationPolicy(OpenValuePartition):
    """
    Interpretation of multiple objectives; no optimizer is implemented.
    """

    LEXICOGRAPHIC = (
        "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#Lexicographic"
    )
    """
    The terms are met in the order of their ranks: a term of a later rank only decides between what the earlier ones leave equal.
    """

    PARETO = "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#Pareto"
    """
    No term takes precedence: a choice is good when none is better in every term.
    """

    WEIGHTED_SUM = (
        "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#WeightedSum"
    )
    """
    The terms are added up, each multiplied by its weight.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            AggregationPolicy.LEXICOGRAPHIC: "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl",
            AggregationPolicy.PARETO: "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl",
            AggregationPolicy.WEIGHTED_SUM: "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl",
        }[self]


class OptimizationDirection(OpenValuePartition):
    """
    Minimization or maximization of a metric.
    """

    MAXIMIZE = "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#Maximize"
    """
    The larger the metric, the better.
    """

    MINIMIZE = "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#Minimize"
    """
    The smaller the metric, the better.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            OptimizationDirection.MAXIMIZE: "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl",
            OptimizationDirection.MINIMIZE: "http://aicor.knowledge/ontologies/objectives-tradeoffs.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class NormalizationSpecification(action_description_core.ActionComponent):
    """
    Declared scale for rendering a metric dimensionless; unknown scales remain unresolved.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#NormalizationSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#scaleParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    scale_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#scaleParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Positive reference scale; can remain unspecified.
    """


@dataclass(eq=False, kw_only=True)
class ObjectiveSet(action_description_core.ActionComponent):
    """
    Objective terms and declared aggregation policy, separately from hard constraints.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveSet",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#aggregationPolicy",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#AggregationPolicy"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#hasTerm",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveTerm"
                    ),
                ),
            ),
            definition=None,
        )

    aggregation_policy: AggregationPolicy | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#aggregationPolicy",
            functional=True,
        ).as_dict(),
    )
    """
    How the terms of the set are weighed against one another.
    """

    hard_constraint: list[action_description_core.ConstraintSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#hardConstraint",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConstraintSpecification",
        ).as_dict(),
    )
    """
    A condition that cannot be traded off as a soft objective.
    """

    has_term: list[ObjectiveTerm] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#hasTerm",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveTerm",
        ).as_dict(),
    )
    """
    A preference of the set: a quantity made as small or as large as it can.
    """


@dataclass(eq=False, kw_only=True)
class ObjectiveTerm(action_description_core.ObjectiveSpecification):
    """
    Preference over a metric parameter with explicit optimization direction.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveTerm",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#direction",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#OptimizationDirection"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#metricParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    direction: OptimizationDirection | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#direction",
            functional=True,
        ).as_dict(),
    )
    """
    Whether the metric is to be as small or as large as it can.
    """

    metric_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#metricParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The quantity the term makes as small or as large as it can.
    """

    normalized_by: NormalizationSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#normalizedBy",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#NormalizationSpecification",
        ).as_dict(),
    )
    """
    Normalization required for weighted sums.
    """

    rank: int | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#rank",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#nonNegativeInteger",
        ).as_dict(),
    )
    """
    Lexicographic rank; smaller values take precedence.
    """

    trades_off_against: list[ObjectiveTerm] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#tradesOffAgainst",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#ObjectiveTerm",
        ).as_dict(),
    )
    """
    A term that can only be improved at the expense of this one, as pouring fast is at the expense of pouring without a spill.
    """

    weight_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/objectives-tradeoffs.owl#weightParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Optional explicit dimensionless weight; no default is inferred.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class HardConstraintProperty(ObjectPropertyDescriptor):
    """
    A condition that cannot be traded off as a soft objective.
    """


@dataclass(kw_only=True, eq=False)
class HasObjectiveSetProperty(action_description_core.HasComponentProperty):
    """
    Objective configuration for this action.
    """


@dataclass(kw_only=True, eq=False)
class HasTermProperty(ObjectPropertyDescriptor):
    """
    A preference of the set: a quantity made as small or as large as it can.
    """


@dataclass(kw_only=True, eq=False)
class MetricParameterProperty(ObjectPropertyDescriptor):
    """
    The quantity the term makes as small or as large as it can.
    """


@dataclass(kw_only=True, eq=False)
class NormalizedByProperty(ObjectPropertyDescriptor):
    """
    Normalization required for weighted sums.
    """


@dataclass(kw_only=True, eq=False)
class ScaleParameterProperty(ObjectPropertyDescriptor):
    """
    Positive reference scale; can remain unspecified.
    """


@dataclass(kw_only=True, eq=False)
class TradesOffAgainstProperty(ObjectPropertyDescriptor):
    """
    A term that can only be improved at the expense of this one, as pouring fast is at the expense of pouring without a spill.
    """

    @classproperty
    def is_symmetric(cls) -> bool:
        """
        Unlike :attr:`ObjectPropertyDescriptor.is_symmetric`, the property is symmetric.
        """
        return True


@dataclass(kw_only=True, eq=False)
class WeightParameterProperty(ObjectPropertyDescriptor):
    """
    Optional explicit dimensionless weight; no default is inferred.
    """


# %% descriptor attachments

ObjectiveSet.hard_constraint = HardConstraintProperty(
    domain=ObjectiveSet, field_name="hard_constraint"
)
action_description_core.ActionDescription.has_objective_set = HasObjectiveSetProperty(
    domain=action_description_core.ActionDescription, field_name="has_objective_set"
)
ObjectiveSet.has_term = HasTermProperty(domain=ObjectiveSet, field_name="has_term")
ObjectiveTerm.metric_parameter = MetricParameterProperty(
    domain=ObjectiveTerm, field_name="metric_parameter"
)
ObjectiveTerm.normalized_by = NormalizedByProperty(
    domain=ObjectiveTerm, field_name="normalized_by"
)
NormalizationSpecification.scale_parameter = ScaleParameterProperty(
    domain=NormalizationSpecification, field_name="scale_parameter"
)
ObjectiveTerm.trades_off_against = TradesOffAgainstProperty(
    domain=ObjectiveTerm, field_name="trades_off_against"
)
ObjectiveTerm.weight_parameter = WeightParameterProperty(
    domain=ObjectiveTerm, field_name="weight_parameter"
)
