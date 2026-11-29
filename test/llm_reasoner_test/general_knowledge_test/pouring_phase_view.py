"""
A phase view of a pouring written by hand into a stereotype, after Flanagan, Bowman and
Johansson (2006): the phases in order, the event each one ends at, what is sensed there,
and what a mismatch leads to.

The tests of the phase view read this one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from llm_reasoner.general_knowledge.description.answer_format import FragmentKey
from llm_reasoner.general_knowledge.description.fragment_encoder import (
    FragmentEncoder,
)
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotype
from llm_reasoner.general_knowledge.description.stereotype_queries import (
    StereotypeQueries,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    CapabilityRequirement,
    ConditionSpecification,
    EntitySpecification,
    ParameterDefinition,
    ParameterSpecification,
    PhaseSpecification,
)
from llm_reasoner.ontology.vocabulary.generated.core.action_execution import (
    DetectedEventKind,
)
from llm_reasoner.ontology.vocabulary.generated.observation.sensorimotor_events import (
    ControlPointSpecification,
    EventBoundarySpecification,
    MismatchSpecification,
    SensoryExpectation,
    SensoryModality,
)
from llm_reasoner.ontology.vocabulary.generated.pouring.pouring_action import (
    PouringDestinationRole,
    PouringManipulatorRole,
    PouringSourceRole,
    PouringThemeRole,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    BooleanExpression,
    Comparison,
    ComparisonOperator,
    Negation,
    OutcomeSpecification,
    ParameterReference,
    StateScope,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    RelationDefinition,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.generated.structure.phases_transitions import (
    FailedTerminalPhase,
    FailureTransition,
    PhaseKind,
    PhaseStructure,
    RecoveryTransition,
)
from llm_reasoner.ontology.vocabulary.lookup import Vocabulary
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity


# %% the view
@dataclass(kw_only=True)
class PouringPhaseView:
    """
    Writes a phase view into the stereotype of a pouring and keeps its parts at hand.

    The source is brought beside the destination, tilted until its content flows,
    held tilted while it flows, tilted back and moved away. Flow is watched for where
    it is to start and where it is to stop: no flow leads to tilting further, a
    transfer gone wrong to giving up.
    """

    stereotype: ActionStereotype
    """
    The stereotype of a pouring the view is written into.
    """

    named: dict[str, DescriptionEntity] = field(default_factory=dict, init=False)
    """
    Every fragment the view adds, by the name it is given.
    """

    def __post_init__(self) -> None:
        """
        Writes the view: the events between the phases, what is sensed at them, what a
        mismatch leads to, and what holds of the phase the content flows in.
        """
        self.flow_starts = self._boundary(
            name="flow_starts",
            leaving=self.tilting,
            entering=self.pouring,
            event_kind=DetectedEventKind.FLOW_STARTED,
            guard=self._flowing_out(name="flow_starts_guard"),
        )
        self.flow_starts.involves = [self.destination]
        self.boundaries = [
            self._boundary(
                name="tilt_starts",
                leaving=self.approaching,
                entering=self.tilting,
                event_kind=DetectedEventKind.TILT_STARTED,
                guard=self._held(name="tilt_starts_guard"),
            ),
            self.flow_starts,
            self._boundary(
                name="flow_ends",
                leaving=self.pouring,
                entering=self.returning,
                event_kind=DetectedEventKind.FLOW_ENDED,
                guard=self._no_longer(
                    name="flow_ends_guard",
                    expression=self._flowing_out_expression(name="flow_ends_flowing"),
                ),
            ),
            self._boundary(
                name="tilt_ends",
                leaving=self.returning,
                entering=self.withdrawing,
                event_kind=DetectedEventKind.TILT_ENDED,
                guard=self._relation(
                    name="tilt_ends_guard",
                    relation=RelationDefinition.UPRIGHT,
                    entities=[self.source],
                ),
            ),
        ]
        self.tilt_starts, _, self.flow_ends, self.tilt_ends = self.boundaries
        self.given_up = self._add(name="given_up", fragment=FailedTerminalPhase())
        self.tilting_further = self._add(
            name="tilting_further",
            fragment=RecoveryTransition(
                from_phase=self.tilting,
                to_phase=self.tilting,
                guard_condition=self._comparison(
                    name="tilting_further_guard",
                    left=ParameterDefinition.POURING_TILT_ANGLE,
                    operator=ComparisonOperator.LESS_THAN,
                    right=ParameterDefinition.MAXIMUM_TILT_ANGLE,
                ),
            ),
        )
        self.giving_up = self._add(
            name="giving_up",
            fragment=FailureTransition(
                from_phase=self.pouring,
                to_phase=self.given_up,
                guard_condition=self._relation(
                    name="giving_up_guard",
                    relation=RelationDefinition.TRANSFER_FAULT,
                    entities=[self.source, self.destination],
                ),
            ),
        )
        self.structure = self._add(
            name="phases",
            fragment=PhaseStructure(
                has_member_phase=[*self.phases_in_order, self.given_up],
                initial_phase=self.approaching,
                has_transition=[*self.boundaries, self.tilting_further, self.giving_up],
            ),
        )
        self.seeing_the_stream = self._expectation(
            name="seeing_the_stream",
            modality=SensoryModality.VISUAL,
            expected=self._relation(
                name="stream_seen",
                relation=RelationDefinition.FLOWING_INTO,
                entities=[self.material, self.destination],
            ),
            predicted_from=[
                ParameterDefinition.FLOW_ONSET_TILT_ANGLE,
                ParameterDefinition.MATERIAL_VISCOSITY,
                ParameterDefinition.SOURCE_INITIAL_FILL,
            ],
        )
        self.feeling_the_load_drop = self._expectation(
            name="feeling_the_load_drop",
            modality=SensoryModality.FORCE_TORQUE,
            expected=self._flowing_out(name="load_dropping"),
            predicted_from=[ParameterDefinition.MATERIAL_DENSITY],
        )
        self.watching_flow_start = self._control_point(
            name="watching_flow_start",
            boundary=self.flow_starts,
            expectations=[self.seeing_the_stream, self.feeling_the_load_drop],
            mismatch_transition=self.tilting_further,
        )
        self.watching_flow_start.mismatch_criterion = [
            self._add(
                name="no_flow",
                fragment=MismatchSpecification(
                    discrepancy_condition=self._no_longer(
                        name="no_flow_condition",
                        expression=self._flowing_out_expression(name="no_flow_flowing"),
                    )
                ),
            )
        ]
        self.seeing_the_stream_stop = self._expectation(
            name="seeing_the_stream_stop",
            modality=SensoryModality.VISUAL,
            expected=self._no_longer(
                name="stream_stopped",
                expression=self._relation_expression(
                    name="stream_still_seen",
                    relation=RelationDefinition.FLOWING_INTO,
                    entities=[self.material, self.destination],
                ),
            ),
            predicted_from=[],
        )
        self.watching_flow_end = self._control_point(
            name="watching_flow_end",
            boundary=self.flow_ends,
            expectations=[self.seeing_the_stream_stop],
            mismatch_transition=self.giving_up,
        )
        self.pouring.entry_condition = self._flowing_out(name="pouring_entry")
        self.pouring.invariant_condition = [self._held(name="pouring_invariant")]
        self.pouring.exit_condition = self._comparison(
            name="enough_delivered",
            left=ParameterDefinition.DELIVERED_AMOUNT,
            operator=ComparisonOperator.GREATER_OR_EQUAL,
            right=ParameterDefinition.TARGET_AMOUNT,
        )
        self.material_moved = self._add(
            name="material_moved",
            fragment=OutcomeSpecification(
                before_condition=self._relation(
                    name="material_in_source",
                    relation=RelationDefinition.CONTAINED_IN,
                    entities=[self.material, self.source],
                    scope=StateScope.PRE_STATE,
                ),
                after_condition=self._relation(
                    name="material_in_destination",
                    relation=RelationDefinition.CONTAINED_IN,
                    entities=[self.material, self.destination],
                    scope=StateScope.POST_STATE,
                ),
            ),
        )
        self.pouring.expected_outcome = [self.material_moved]
        description = self.stereotype.description
        description.has_phase_structure = [self.structure]
        description.has_event_boundary = list(self.boundaries)
        description.has_control_point = [
            self.watching_flow_start,
            self.watching_flow_end,
        ]
        self.stereotype.add_fragments(
            fragments=list(self.named.values()),
            identifiers={id(fragment): name for name, fragment in self.named.items()},
        )

    def statement(self, *, vocabulary: Vocabulary) -> dict:
        """
        :return: The view as a model would state it for a stereotype that does not
            hold it yet: every fragment the view adds, and the fields it gives the
            phase the content flows in.
        """
        encoder = FragmentEncoder(
            vocabulary=vocabulary, identifiers=self.stereotype.identifiers
        )
        return {
            FragmentKey.FRAGMENTS: [
                *(encoder.entry(fragment=added) for added in self.named.values()),
                encoder.entry(
                    fragment=self.pouring,
                    field_names=[
                        "entry_condition",
                        "exit_condition",
                        "invariant_condition",
                        "expected_outcome",
                    ],
                ),
            ]
        }

    # %% what the stereotype holds already
    @property
    def queries(self) -> StereotypeQueries:
        """
        The queries finding what the stereotype states for a declared term.
        """
        return StereotypeQueries(stereotype=self.stereotype)

    @property
    def phases_in_order(self) -> list[PhaseSpecification]:
        """
        The five phases of a pouring, in the order the view runs through them.
        """
        return [
            self.queries.phase_of_kind(phase_kind=kind)
            for kind in (
                PhaseKind.APPROACH,
                PhaseKind.TILT_TO_FLOW_ONSET,
                PhaseKind.STEADY_POUR,
                PhaseKind.RETURN_UPRIGHT,
                PhaseKind.WITHDRAW,
            )
        ]

    @property
    def approaching(self) -> PhaseSpecification:
        """
        The phase the source is brought beside the destination in.
        """
        return self.phases_in_order[0]

    @property
    def tilting(self) -> PhaseSpecification:
        """
        The phase the source is tilted in until its content flows.
        """
        return self.phases_in_order[1]

    @property
    def pouring(self) -> PhaseSpecification:
        """
        The phase the content flows in.
        """
        return self.phases_in_order[2]

    @property
    def returning(self) -> PhaseSpecification:
        """
        The phase the source is tilted back in.
        """
        return self.phases_in_order[3]

    @property
    def withdrawing(self) -> PhaseSpecification:
        """
        The phase the source is moved away in.
        """
        return self.phases_in_order[4]

    def _filler(self, *, role_class: type) -> EntitySpecification:
        """
        :return: The specification of what fills the role of that class.
        """
        return self.queries.role_specification(
            role_class=role_class
        ).has_entity_specification

    @property
    def source(self) -> EntitySpecification:
        """
        What is poured from.
        """
        return self._filler(role_class=PouringSourceRole)

    @property
    def destination(self) -> EntitySpecification:
        """
        What is poured into.
        """
        return self._filler(role_class=PouringDestinationRole)

    @property
    def material(self) -> EntitySpecification:
        """
        What is poured.
        """
        return self._filler(role_class=PouringThemeRole)

    @property
    def manipulator(self) -> EntitySpecification:
        """
        What holds and tilts the source.
        """
        return self._filler(role_class=PouringManipulatorRole)

    def parameter(self, *, quantity: ParameterDefinition) -> ParameterSpecification:
        """
        :return: The parameter of the stereotype naming the quantity.
        """
        return self.queries.parameter_naming(quantity=quantity)

    # %% writing fragments
    def _add(self, *, name: str, fragment: DescriptionEntity) -> DescriptionEntity:
        """
        :return: The fragment, kept under the name.
        """
        self.named[name] = fragment
        return fragment

    def _condition(
        self, *, name: str, expression: BooleanExpression
    ) -> ConditionSpecification:
        """
        :return: A condition stating the expression, kept under the name.
        """
        return self._add(
            name=name, fragment=ConditionSpecification(has_expression=[expression])
        )

    def _relation_expression(
        self,
        *,
        name: str,
        relation: RelationDefinition,
        entities: list[EntitySpecification],
        scope: StateScope = StateScope.CURRENT_STATE,
    ) -> AtomicCondition:
        """
        :return: An expression saying that the relation holds of the entities, in the
            order of the relation's arguments.
        """
        bindings = [
            self._add(
                name=f"{name}_argument_{position}",
                fragment=ArgumentBinding(binds_argument=argument, binds_entity=entity),
            )
            for position, (argument, entity) in enumerate(
                zip(relation.has_argument_definition, entities), start=1
            )
        ]
        pattern = self._add(
            name=f"{name}_pattern",
            fragment=RelationPattern(
                uses_relation=relation, has_argument_binding=bindings
            ),
        )
        return self._add(
            name=f"{name}_expression",
            fragment=AtomicCondition(has_pattern=pattern, in_scope=[scope]),
        )

    def _relation(
        self,
        *,
        name: str,
        relation: RelationDefinition,
        entities: list[EntitySpecification],
        scope: StateScope = StateScope.CURRENT_STATE,
    ) -> ConditionSpecification:
        """
        :return: A condition saying that the relation holds of the entities.
        """
        return self._condition(
            name=name,
            expression=self._relation_expression(
                name=name, relation=relation, entities=entities, scope=scope
            ),
        )

    def _flowing_out_expression(self, *, name: str) -> AtomicCondition:
        """
        :return: An expression saying that the material is leaving the source.
        """
        return self._relation_expression(
            name=name,
            relation=RelationDefinition.FLOWING_OUT_OF,
            entities=[self.material, self.source],
        )

    def _flowing_out(self, *, name: str) -> ConditionSpecification:
        """
        :return: A condition saying that the material is leaving the source.
        """
        return self._condition(
            name=name, expression=self._flowing_out_expression(name=name)
        )

    def _held(self, *, name: str) -> ConditionSpecification:
        """
        :return: A condition saying that the manipulator holds the source.
        """
        return self._relation(
            name=name,
            relation=RelationDefinition.HOLDS,
            entities=[self.manipulator, self.source],
        )

    def _no_longer(
        self, *, name: str, expression: BooleanExpression
    ) -> ConditionSpecification:
        """
        :return: A condition saying that the expression does not hold.
        """
        negation = self._add(
            name=f"{name}_negation", fragment=Negation(has_operand=[expression])
        )
        return self._condition(name=name, expression=negation)

    def _comparison(
        self,
        *,
        name: str,
        left: ParameterDefinition,
        operator: ComparisonOperator,
        right: ParameterDefinition,
    ) -> ConditionSpecification:
        """
        :return: A condition comparing the values of two quantities of the action.
        """
        operands = [
            self._add(
                name=f"{name}_{side}",
                fragment=ParameterReference(
                    parameter=self.parameter(quantity=quantity),
                    in_scope=[StateScope.CURRENT_STATE],
                ),
            )
            for side, quantity in (("left", left), ("right", right))
        ]
        expression = self._add(
            name=f"{name}_expression",
            fragment=Comparison(
                left_operand=operands[0], operator=operator, right_operand=operands[1]
            ),
        )
        return self._condition(name=name, expression=expression)

    def _boundary(
        self,
        *,
        name: str,
        leaving: PhaseSpecification,
        entering: PhaseSpecification,
        event_kind: DetectedEventKind,
        guard: ConditionSpecification,
    ) -> EventBoundarySpecification:
        """
        :return: The boundary between two phases as an event happening to the source.
        """
        return self._add(
            name=name,
            fragment=EventBoundarySpecification(
                from_phase=leaving,
                to_phase=entering,
                guard_condition=guard,
                event_kind=event_kind,
                happens_to=self.source,
            ),
        )

    def _expectation(
        self,
        *,
        name: str,
        modality: SensoryModality,
        expected: ConditionSpecification,
        predicted_from: list[ParameterDefinition],
    ) -> SensoryExpectation:
        """
        :return: What is expected to be sensed in one modality, with the quantities it
            is predicted from.
        """
        return self._add(
            name=name,
            fragment=SensoryExpectation(
                modality=[modality],
                expected_condition=expected,
                requires_capability=[
                    self._add(
                        name=f"{name}_capability", fragment=CapabilityRequirement()
                    )
                ],
                prediction_basis=[
                    self.parameter(quantity=quantity) for quantity in predicted_from
                ],
            ),
        )

    def _control_point(
        self,
        *,
        name: str,
        boundary: EventBoundarySpecification,
        expectations: list[SensoryExpectation],
        mismatch_transition: RecoveryTransition | FailureTransition,
    ) -> ControlPointSpecification:
        """
        :return: The point at a boundary where what is sensed is compared with what
            is expected.
        """
        return self._add(
            name=name,
            fragment=ControlPointSpecification(
                at_boundary=boundary,
                has_expectation=expectations,
                observation_requirement=[
                    self._add(
                        name=f"{name}_capability", fragment=CapabilityRequirement()
                    )
                ],
                mismatch_transition=mismatch_transition,
            ),
        )
