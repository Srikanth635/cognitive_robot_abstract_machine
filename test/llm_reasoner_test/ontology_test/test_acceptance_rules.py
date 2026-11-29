"""
Tests of the rules a description has to pass: the restrictions and ranges the ontologies
state, read closed-world, and the structural rules of their shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from llm_reasoner.ontology.acceptance.derived import (
    ClassExpressionWording,
    DerivedRule,
    RangesHold,
    RangeViolation,
    RestrictionsHold,
    RestrictionViolation,
)
from llm_reasoner.ontology.acceptance.exceptions import UnsupportedClassExpression
from llm_reasoner.ontology.acceptance.restrictions import ClosedWorldMembership
from llm_reasoner.ontology.acceptance.rules import Severity
from llm_reasoner.ontology.acceptance.shapes import (
    ShapesHold,
    StructureShape,
    StructureShapes,
)
from llm_reasoner.ontology.acceptance.suite import OntologyRulesSuite
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    DefinedParameter,
    EntitySpecification,
    EvidenceKind,
    EvidenceRecord,
    ParameterDefinition,
    ParameterSpecification,
    RoleSpecification,
    Unit,
)
from llm_reasoner.ontology.vocabulary.generated.domains.object_manipulation import (
    PickupDescription,
)
from llm_reasoner.ontology.vocabulary.generated.structure import participants_relations
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import (
    ClassExpression,
    ComplementOf,
    EnumeratedClass,
    IntersectionOf,
    NamedClass,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    TermName,
    UnionOf,
)


# %% fixtures
@pytest.fixture(scope="module")
def vocabulary() -> Vocabulary:
    return Vocabulary.from_shipped_ontologies()


@pytest.fixture(scope="module")
def membership(vocabulary: Vocabulary) -> ClosedWorldMembership:
    return ClosedWorldMembership(vocabulary=vocabulary)


@pytest.fixture(scope="module")
def shapes(vocabulary: Vocabulary) -> StructureShapes:
    return StructureShapes.from_vocabulary(vocabulary=vocabulary)


@pytest.fixture(scope="module")
def suite(vocabulary: Vocabulary) -> OntologyRulesSuite:
    return OntologyRulesSuite.from_vocabulary(vocabulary=vocabulary)


def tilt_angle(**stated) -> ParameterSpecification:
    """
    :return: The tilt angle of a pouring with everything its rules require, but for what
        is stated otherwise.
    """
    definition = ParameterDefinition.POURING_TILT_ANGLE
    complete = {
        "has_parameter_definition": definition,
        "numeric_value": 1.2,
        "lower_bound": 1.0,
        "upper_bound": 1.5,
        "unit_iri": definition.canonical_unit.value,
        "has_value_evidence": EvidenceRecord(
            evidence_kind=definition.required_origin, evidence_text=["estimated"]
        ),
    }
    return ParameterSpecification(**{**complete, **stated})


def property_iri(*, field_name: str) -> str:
    """
    :return: The IRI of the property a field of a parameter stands for.
    """
    return PropertyTerm.of_field(
        clazz=ParameterSpecification, field_name=field_name
    ).iri


def has_definition(*, definition: ParameterDefinition) -> PropertyRestriction:
    """
    :return: The restriction to the parameters of one definition.
    """
    return PropertyRestriction(
        property_iri=property_iri(field_name="has_parameter_definition"),
        quantifier=Quantifier.VALUE,
        value=definition.value,
    )


@dataclass(frozen=True, kw_only=True)
class ExpressionOfUnknownKind(ClassExpression):
    """
    A class expression of a kind the closed-world reading was never taught.
    """


# %% closed-world membership
class TestClosedWorldMembership:
    """
    Which entities belong to a class expression when what is absent counts as false.
    """

    def test_a_named_class_holds_its_instances(self, membership):
        parameter, evidence = tilt_angle(), EvidenceRecord()

        members = membership.members(
            expression=NamedClass(iri=ParameterSpecification.term.iri),
            entities=[parameter, evidence],
        )

        assert members == [parameter]

    def test_a_defined_class_holds_what_meets_its_definition(self, membership):
        defined, undefined = tilt_angle(), ParameterSpecification()

        members = membership.members(
            expression=NamedClass(iri=DefinedParameter.term.iri),
            entities=[defined, undefined],
        )

        assert members == [defined]

    def test_a_value_restriction_holds_the_entities_having_the_value(self, membership):
        tilt = tilt_angle()
        duration = tilt_angle(
            has_parameter_definition=ParameterDefinition.POUR_DURATION
        )

        members = membership.members(
            expression=has_definition(definition=ParameterDefinition.POUR_DURATION),
            entities=[tilt, duration],
        )

        assert members == [duration]

    def test_an_absent_value_fails_an_existential_restriction(self, membership):
        stated, unstated = tilt_angle(), tilt_angle(has_value_evidence=None)

        members = membership.members(
            expression=PropertyRestriction(
                property_iri=property_iri(field_name="has_value_evidence"),
                quantifier=Quantifier.SOME,
                filler=NamedClass(iri=EvidenceRecord.term.iri),
            ),
            entities=[stated, unstated],
        )

        assert members == [stated]

    def test_a_universal_restriction_holds_the_entities_without_other_values(
        self, membership
    ):
        estimated = tilt_angle()
        unstated = tilt_angle(has_value_evidence=None)

        members = membership.members(
            expression=PropertyRestriction(
                property_iri=property_iri(field_name="has_value_evidence"),
                quantifier=Quantifier.ONLY,
                filler=NamedClass(iri=ParameterSpecification.term.iri),
            ),
            entities=[estimated, unstated],
        )

        assert members == [unstated]

    @pytest.mark.parametrize(
        "quantifier, expected_positions",
        [
            (Quantifier.MINIMUM, [0]),
            (Quantifier.MAXIMUM, [0, 1]),
            (Quantifier.EXACTLY, [0]),
        ],
    )
    def test_a_cardinality_restriction_counts_the_values(
        self, membership, quantifier, expected_positions
    ):
        entities = [tilt_angle(), tilt_angle(has_value_evidence=None)]

        members = membership.members(
            expression=PropertyRestriction(
                property_iri=property_iri(field_name="has_value_evidence"),
                quantifier=quantifier,
                cardinality=1,
            ),
            entities=entities,
        )

        assert members == [entities[position] for position in expected_positions]

    def test_an_enumerated_class_holds_its_members(self, membership):
        members = membership.members(
            expression=EnumeratedClass(members=(EvidenceKind.OBSERVATION.value,)),
            entities=[EvidenceKind.OBSERVATION, EvidenceKind.LLM_GENERATION],
        )

        assert members == [EvidenceKind.OBSERVATION]

    def test_expressions_combine(self, membership):
        tilt = tilt_angle()
        duration = tilt_angle(
            has_parameter_definition=ParameterDefinition.POUR_DURATION
        )
        evidence = EvidenceRecord()
        is_parameter = NamedClass(iri=ParameterSpecification.term.iri)
        is_duration = has_definition(definition=ParameterDefinition.POUR_DURATION)
        entities = [tilt, duration, evidence]

        assert membership.members(
            expression=IntersectionOf(operands=(is_parameter, is_duration)),
            entities=entities,
        ) == [duration]
        assert membership.members(
            expression=UnionOf(
                operands=(is_duration, NamedClass(iri=EvidenceRecord.term.iri))
            ),
            entities=entities,
        ) == [duration, evidence]
        assert membership.members(
            expression=ComplementOf(operand=is_parameter), entities=entities
        ) == [evidence]

    def test_an_expression_of_an_unknown_kind_is_refused(self, membership):
        with pytest.raises(UnsupportedClassExpression):
            membership.members(expression=ExpressionOfUnknownKind(), entities=[])


# %% restrictions
class TestRestrictionsHold:
    """
    Every fragment meets the restrictions of its classes.
    """

    def test_a_complete_parameter_meets_them(self, membership):
        rule = RestrictionsHold(membership=membership)

        assert rule.violations(fragments=[tilt_angle()]) == []

    def test_a_parameter_with_a_definition_must_give_what_a_defined_one_gives(
        self, membership
    ):
        parameter = tilt_angle(has_value_evidence=None, unit_iri=None)

        violations = RestrictionsHold(membership=membership).violations(
            fragments=[parameter]
        )

        assert {type(violation) for violation in violations} == {RestrictionViolation}
        assert {violation.rule for violation in violations} == {
            DerivedRule.RESTRICTIONS_HOLD
        }
        assert {violation.owner for violation in violations} == {DefinedParameter}
        assert {violation.expression.property_iri for violation in violations} == {
            property_iri(field_name="has_value_evidence"),
            property_iri(field_name="unit_iri"),
        }
        assert all(violation.fragment is parameter for violation in violations)

    def test_a_parameter_without_a_definition_is_not_held_to_them(self, membership):
        rule = RestrictionsHold(membership=membership)

        assert rule.violations(fragments=[ParameterSpecification()]) == []


# %% ranges
class TestRangesHold:
    """
    Every value is of the type its field allows.
    """

    def test_values_of_the_allowed_types_pass(self, membership):
        rule = RangesHold(membership=membership)

        assert rule.violations(fragments=[tilt_angle()]) == []

    def test_an_integer_counts_as_a_number(self, membership):
        rule = RangesHold(membership=membership)

        assert rule.violations(fragments=[tilt_angle(numeric_value=1)]) == []

    def test_a_value_of_another_type_is_reported_with_its_field(self, membership):
        parameter = tilt_angle(numeric_value="steep")

        (violation,) = RangesHold(membership=membership).violations(
            fragments=[parameter]
        )

        assert isinstance(violation, RangeViolation)
        assert violation.rule == DerivedRule.RANGES_HOLD
        assert violation.fragment is parameter
        assert violation.field_name == "numeric_value"

    def test_a_fragment_of_the_wrong_class_is_reported(self, membership):
        parameter = tilt_angle(has_value_evidence=EntitySpecification(label="cup"))

        (violation,) = RangesHold(membership=membership).violations(
            fragments=[parameter]
        )

        assert violation.field_name == "has_value_evidence"


# %% class expressions in words
class TestClassExpressionWording:
    """
    A class expression in words, as a violation states what is required.
    """

    def test_a_restriction_names_its_field_and_its_class(self, vocabulary):
        worded = ClassExpressionWording(vocabulary=vocabulary).describe(
            expression=PropertyRestriction(
                property_iri=property_iri(field_name="has_value_evidence"),
                quantifier=Quantifier.SOME,
                filler=NamedClass(iri=EvidenceRecord.term.iri),
            )
        )

        assert worded == f"has_value_evidence has a {EvidenceRecord.__name__}"

    def test_a_value_restriction_names_the_value(self, vocabulary):
        definition = ParameterDefinition.POUR_DURATION

        worded = ClassExpressionWording(vocabulary=vocabulary).describe(
            expression=has_definition(definition=definition)
        )

        assert worded == (
            f"has_parameter_definition is {TermName(iri=definition.value).local_name}"
        )

    def test_a_defined_class_is_followed_by_its_definition_once(self, vocabulary):
        wording = ClassExpressionWording(vocabulary=vocabulary)
        defined = NamedClass(iri=DefinedParameter.term.iri)

        explained = wording.describe(expression=defined)

        assert explained == (
            f"{DefinedParameter.__name__}, that is: "
            + wording.describe(
                expression=DefinedParameter.term.definition,
                explains_definitions=False,
            )
        )
        assert (
            wording.describe(expression=defined, explains_definitions=False)
            == DefinedParameter.__name__
        )


# %% shapes
def pickup_supported_by_the_table(
    *, picked: EntitySpecification | None
) -> PickupDescription:
    """
    :param picked: The picked object; ``None`` to have the table itself picked.
    :return: A pickup whose support is a table.
    """
    table = EntitySpecification(label="table")
    return PickupDescription(
        has_role_specification=[
            RoleSpecification(
                specifies_role=participants_relations.SupportRole(),
                has_entity_specification=table,
            ),
            RoleSpecification(
                specifies_role=participants_relations.ThemeRole(),
                has_entity_specification=table if picked is None else picked,
            ),
        ]
    )


class TestShapesHold:
    """
    The structural rules the shapes beside the ontologies state.
    """

    def test_every_shipped_shape_is_read_with_its_target(self, shapes, vocabulary):
        targets = {shape.target for shape in shapes.shapes} - {None}

        assert shapes.shapes
        assert targets <= set(vocabulary.classes)
        assert [shape.iri for shape in shapes.shapes] == sorted(
            shape.iri for shape in shapes.shapes
        )

    def test_a_support_playing_another_role_breaks_the_support_rule(self, shapes):
        pickup = pickup_supported_by_the_table(picked=None)
        support_rule = self.support_rule(shapes=shapes)

        (violation,) = ShapesHold(
            shapes=shapes, checked_shapes=frozenset({support_rule.iri})
        ).violations(fragments=[pickup])

        assert violation.fragment is pickup
        assert violation.shape == support_rule.iri
        assert violation.rule == TermName(iri=str(support_rule.iri)).local_name
        assert violation.severity is Severity.ERROR
        assert violation.reason.startswith(support_rule.description)

    def test_a_support_of_its_own_meets_the_support_rule(self, shapes):
        pickup = pickup_supported_by_the_table(picked=EntitySpecification(label="cup"))
        support_rule = self.support_rule(shapes=shapes)

        violations = ShapesHold(
            shapes=shapes, checked_shapes=frozenset({support_rule.iri})
        ).violations(fragments=[pickup])

        assert violations == []

    def test_only_the_checked_shapes_report(self, shapes):
        pickup = pickup_supported_by_the_table(picked=None)
        another = next(
            shape.iri
            for shape in shapes.shapes
            if shape.iri != self.support_rule(shapes=shapes).iri
        )

        every = ShapesHold(shapes=shapes).violations(fragments=[pickup])
        chosen = ShapesHold(
            shapes=shapes, checked_shapes=frozenset({another})
        ).violations(fragments=[pickup])

        assert self.support_rule(shapes=shapes).iri in {
            violation.shape for violation in every
        }
        assert {violation.shape for violation in chosen} <= {another}

    def test_a_rule_broken_by_the_ontologies_own_terms_is_not_reported(self, shapes):
        assert ShapesHold(shapes=shapes).violations(fragments=[]) == []

    def test_the_fragments_reached_are_validated_but_not_reported(self, shapes):
        evidence = EvidenceRecord()
        parameter = tilt_angle(has_value_evidence=evidence)
        rule = ShapesHold(shapes=shapes)

        reached = rule.reachable_fragments(fragments=[parameter])
        of_the_parameter = rule.violations(fragments=[parameter])
        of_both = rule.violations(fragments=[parameter, evidence])

        assert reached == [parameter, evidence]
        assert all(violation.fragment is parameter for violation in of_the_parameter)
        assert evidence in [violation.fragment for violation in of_both]

    @staticmethod
    def support_rule(*, shapes: StructureShapes) -> StructureShape:
        """
        :return: The shape stating that a support plays no other role.
        """
        (shape,) = [
            shape
            for shape in shapes.shapes
            if TermName(iri=str(shape.iri)).local_name
            == "PrimarySupportConsistencyShape"
        ]
        return shape


# %% the suite
class TestOntologyRulesSuite:
    """
    The rules the ontologies state, checked together.
    """

    def test_a_complete_parameter_passes_every_rule(self, suite):
        assert suite.violations(fragments=[tilt_angle()]) == []

    def test_the_suite_reports_what_each_of_its_rules_reports(self, suite):
        parameter = tilt_angle(numeric_value="steep", unit_iri=Unit.SECOND.value)

        violations = suite.violations(fragments=[parameter])

        assert violations == [
            violation
            for rule in suite.rules
            for violation in rule.violations(fragments=[parameter])
        ]
        assert DerivedRule.RANGES_HOLD in {violation.rule for violation in violations}

    def test_a_unit_of_another_kind_of_quantity_breaks_the_parameter_shape(self, suite):
        parameter = tilt_angle(unit_iri=Unit.SECOND.value)

        violations = suite.violations(fragments=[parameter])

        assert [violation.rule for violation in violations] == ["ParameterShape"]
