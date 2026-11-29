"""


Generated from ``conditions-outcomes.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.structure import participants_relations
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


class ComparisonOperator(OpenValuePartition):
    """
    A supported decimal comparison operator.
    """

    EQUAL = "http://aicor.knowledge/ontologies/conditions-outcomes.owl#Equal"
    """
    Equal
    """

    GREATER_OR_EQUAL = (
        "http://aicor.knowledge/ontologies/conditions-outcomes.owl#GreaterOrEqual"
    )
    """
    Greater Or Equal
    """

    GREATER_THAN = (
        "http://aicor.knowledge/ontologies/conditions-outcomes.owl#GreaterThan"
    )
    """
    Greater Than
    """

    LESS_OR_EQUAL = (
        "http://aicor.knowledge/ontologies/conditions-outcomes.owl#LessOrEqual"
    )
    """
    Less Or Equal
    """

    LESS_THAN = "http://aicor.knowledge/ontologies/conditions-outcomes.owl#LessThan"
    """
    Less Than
    """

    NOT_EQUAL = "http://aicor.knowledge/ontologies/conditions-outcomes.owl#NotEqual"
    """
    Not Equal
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            ComparisonOperator.EQUAL: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            ComparisonOperator.GREATER_OR_EQUAL: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            ComparisonOperator.GREATER_THAN: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            ComparisonOperator.LESS_OR_EQUAL: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            ComparisonOperator.LESS_THAN: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            ComparisonOperator.NOT_EQUAL: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
        }[self]


class StateScope(OpenValuePartition):
    """
    Symbolic evaluation scope. It is not an observed world state.
    """

    CURRENT_STATE = (
        "http://aicor.knowledge/ontologies/conditions-outcomes.owl#CurrentState"
    )
    """
    Current State
    """

    POST_STATE = "http://aicor.knowledge/ontologies/conditions-outcomes.owl#PostState"
    """
    Post State
    """

    PRE_STATE = "http://aicor.knowledge/ontologies/conditions-outcomes.owl#PreState"
    """
    Pre State
    """

    TASK_CONTEXT = (
        "http://aicor.knowledge/ontologies/conditions-outcomes.owl#TaskContext"
    )
    """
    Task Context
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            StateScope.CURRENT_STATE: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            StateScope.POST_STATE: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            StateScope.PRE_STATE: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
            StateScope.TASK_CONTEXT: "http://aicor.knowledge/ontologies/conditions-outcomes.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class Expression(DescriptionEntity):
    """
    A symbolic expression. Expressions are not physical events or truth assertions.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#Expression",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Description",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#inScope",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#StateScope"
                    ),
                ),
            ),
            definition=None,
        )

    requires_capability: list[action_description_core.CapabilityRequirement] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement",
        ).as_dict(),
    )
    """
    Abstract capability required by a description. This relation states a requirement, not satisfaction, provider availability or execution readiness. Specialized properties retain the kind of requiring description.
    """

    in_scope: list[StateScope] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#inScope",
            functional=False,
        ).as_dict(),
    )
    """
    Scope of an atomic condition, a parameter reference or an observation requirement.
    """


@dataclass(eq=False, kw_only=True)
class BooleanExpression(Expression):
    """
    An expression evaluated as true, false or unknown under explicit external inputs.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#BooleanExpression",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    has_operand: list[BooleanExpression] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasOperand",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#BooleanExpression",
        ).as_dict(),
    )
    """
    Child expression. Arity is constrained by the concrete expression type.
    """


@dataclass(eq=False, kw_only=True)
class AtomicCondition(BooleanExpression):
    """
    Truth of a relation pattern in an explicit state scope.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#AtomicCondition",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasPattern",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/participants-relations.owl#RelationPattern"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#inScope",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#StateScope"
                    ),
                ),
            ),
            definition=None,
        )

    has_pattern: participants_relations.RelationPattern | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasPattern",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/participants-relations.owl#RelationPattern",
        ).as_dict(),
    )
    """
    Relation pattern whose truth is requested.
    """


@dataclass(eq=False, kw_only=True)
class Comparison(BooleanExpression):
    """
    Numeric comparison of two value expressions. Incompatible or absent units yield unknown.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#Comparison",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#leftOperand",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#ValueExpression"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#operator",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#ComparisonOperator"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#rightOperand",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#ValueExpression"
                    ),
                ),
            ),
            definition=None,
        )

    left_operand: ValueExpression | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#leftOperand",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#ValueExpression",
        ).as_dict(),
    )
    """
    Left-hand numeric expression.
    """

    operator: ComparisonOperator | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#operator",
            functional=True,
        ).as_dict(),
    )
    """
    Numeric comparison operator.
    """

    right_operand: ValueExpression | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#rightOperand",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#ValueExpression",
        ).as_dict(),
    )
    """
    Right-hand numeric expression.
    """


@dataclass(eq=False, kw_only=True)
class Conjunction(BooleanExpression):
    """
    Logical AND of two or more operands under strong Kleene three-valued logic.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#Conjunction",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasOperand",
                    quantifier=Quantifier.MINIMUM,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#BooleanExpression"
                    ),
                    cardinality=2,
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Disjunction(BooleanExpression):
    """
    Logical OR of two or more operands under strong Kleene three-valued logic.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#Disjunction",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasOperand",
                    quantifier=Quantifier.MINIMUM,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#BooleanExpression"
                    ),
                    cardinality=2,
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Negation(BooleanExpression):
    """
    Logical NOT of one operand; unknown remains unknown. Not negation-as-failure.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#Negation",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#hasOperand",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#BooleanExpression"
                    ),
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class OutcomeSpecification(action_description_core.ActionComponent):
    """
    Desired or expected transition between conditions. Does not assert that it occurred.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#OutcomeSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#afterCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#beforeCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    after_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#afterCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Condition after the described transition.
    """

    before_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#beforeCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Condition before the described transition.
    """


@dataclass(eq=False, kw_only=True)
class ValueExpression(Expression):
    """
    Quantity expression with a unit identifier.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#ValueExpression",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ParameterReference(ValueExpression):
    """
    Reference to an unspecified or externally supplied parameter in a particular state.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#ParameterReference",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#inScope",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#StateScope"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#parameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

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


@dataclass(eq=False, kw_only=True)
class QuantityConstant(ValueExpression):
    """
    Explicit decimal quantity and unit, including dimensionless quantities with an explicit unit identifier.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#QuantityConstant",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#unitIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#decimalValue",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#decimal"),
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

    decimal_value: float | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#decimalValue",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#decimal",
        ).as_dict(),
    )
    """
    Constant decimal value.
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class AfterConditionProperty(ObjectPropertyDescriptor):
    """
    Condition after the described transition.
    """


@dataclass(kw_only=True, eq=False)
class BeforeConditionProperty(ObjectPropertyDescriptor):
    """
    Condition before the described transition.
    """


@dataclass(kw_only=True, eq=False)
class HasExpressionProperty(ObjectPropertyDescriptor):
    """
    Root expression for a condition specification.
    """


@dataclass(kw_only=True, eq=False)
class HasOperandProperty(ObjectPropertyDescriptor):
    """
    Child expression. Arity is constrained by the concrete expression type.
    """


@dataclass(kw_only=True, eq=False)
class HasOutcomeProperty(action_description_core.HasComponentProperty):
    """
    Transition specification for an action.
    """


@dataclass(kw_only=True, eq=False)
class HasPatternProperty(ObjectPropertyDescriptor):
    """
    Relation pattern whose truth is requested.
    """


@dataclass(kw_only=True, eq=False)
class LeftOperandProperty(ObjectPropertyDescriptor):
    """
    Left-hand numeric expression.
    """


@dataclass(kw_only=True, eq=False)
class ParameterProperty(ObjectPropertyDescriptor):
    """
    Referenced parameter specification.
    """


@dataclass(kw_only=True, eq=False)
class RightOperandProperty(ObjectPropertyDescriptor):
    """
    Right-hand numeric expression.
    """


@dataclass(kw_only=True, eq=False)
class ValidWhenProperty(ObjectPropertyDescriptor):
    """
    Condition under which it is valid.
    """


# %% descriptor attachments

Expression.requires_capability = action_description_core.RequiresCapabilityProperty(
    domain=Expression, field_name="requires_capability"
)
OutcomeSpecification.after_condition = AfterConditionProperty(
    domain=OutcomeSpecification, field_name="after_condition"
)
OutcomeSpecification.before_condition = BeforeConditionProperty(
    domain=OutcomeSpecification, field_name="before_condition"
)
action_description_core.ConditionSpecification.has_expression = HasExpressionProperty(
    domain=action_description_core.ConditionSpecification, field_name="has_expression"
)
BooleanExpression.has_operand = HasOperandProperty(
    domain=BooleanExpression, field_name="has_operand"
)
action_description_core.ActionDescription.has_outcome = HasOutcomeProperty(
    domain=action_description_core.ActionDescription, field_name="has_outcome"
)
AtomicCondition.has_pattern = HasPatternProperty(
    domain=AtomicCondition, field_name="has_pattern"
)
Comparison.left_operand = LeftOperandProperty(
    domain=Comparison, field_name="left_operand"
)
ParameterReference.parameter = ParameterProperty(
    domain=ParameterReference, field_name="parameter"
)
Comparison.right_operand = RightOperandProperty(
    domain=Comparison, field_name="right_operand"
)
