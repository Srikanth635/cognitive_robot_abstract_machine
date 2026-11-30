"""


Generated from ``phases-transitions.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.core import action_execution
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


class PhaseKind(OpenValuePartition):
    """
    A kind of phase that an action profile names, such as tilting a container until its content flows; a task concept, never a phase occurrence.
    """

    APPROACH = "http://aicor.knowledge/ontologies/pouring-action.owl#Approach"
    """
    Bringing the held source upright beside the destination, at the height it pours from.
    """

    RETURN_UPRIGHT = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#ReturnUpright"
    )
    """
    Tilting the source back upright, so its content stops flowing.
    """

    STEADY_POUR = "http://aicor.knowledge/ontologies/pouring-action.owl#SteadyPour"
    """
    Keeping the source tilted while its content flows into the destination.
    """

    TILT_TO_FLOW_ONSET = (
        "http://aicor.knowledge/ontologies/pouring-action.owl#TiltToFlowOnset"
    )
    """
    Tilting the source until its content starts to flow out of it.
    """

    WITHDRAW = "http://aicor.knowledge/ontologies/pouring-action.owl#Withdraw"
    """
    Moving the source away from the destination.
    """

    @property
    def action_kind(self) -> action_description_core.ActionKind:
        """
        The kind of action a phase of this kind is a phase of.
        """
        return {
            PhaseKind.APPROACH: action_description_core.ActionKind.POURING,
            PhaseKind.RETURN_UPRIGHT: action_description_core.ActionKind.POURING,
            PhaseKind.STEADY_POUR: action_description_core.ActionKind.POURING,
            PhaseKind.TILT_TO_FLOW_ONSET: action_description_core.ActionKind.POURING,
            PhaseKind.WITHDRAW: action_description_core.ActionKind.POURING,
        }[self]

    @property
    def beginning_event_kind(self) -> action_execution.DetectedEventKind:
        """
        The kind of event, detected or read off the recordings of a run, that a phase of this kind begins at.
        """
        return {
            PhaseKind.APPROACH: action_execution.DetectedEventKind.TRANSLATION_STARTED,
            PhaseKind.RETURN_UPRIGHT: action_execution.DetectedEventKind.FLOW_ENDED,
            PhaseKind.STEADY_POUR: action_execution.DetectedEventKind.FLOW_STARTED,
            PhaseKind.TILT_TO_FLOW_ONSET: action_execution.DetectedEventKind.TILT_STARTED,
            PhaseKind.WITHDRAW: action_execution.DetectedEventKind.TILT_ENDED,
        }[self]

    @property
    def ending_event_kind(self) -> action_execution.DetectedEventKind:
        """
        The kind of event, detected or read off the recordings of a run, that a phase of this kind ends at.
        """
        return {
            PhaseKind.APPROACH: action_execution.DetectedEventKind.TILT_STARTED,
            PhaseKind.RETURN_UPRIGHT: action_execution.DetectedEventKind.TILT_ENDED,
            PhaseKind.STEADY_POUR: action_execution.DetectedEventKind.FLOW_ENDED,
            PhaseKind.TILT_TO_FLOW_ONSET: action_execution.DetectedEventKind.FLOW_STARTED,
            PhaseKind.WITHDRAW: action_execution.DetectedEventKind.TRANSLATION_ENDED,
        }[self]

    @property
    def continues_motion_of(self) -> PhaseKind | None:
        """
        The kind of phase whose motion a phase of this kind keeps running, instead of starting a motion of its own.
        """
        return {
            PhaseKind.STEADY_POUR: PhaseKind.TILT_TO_FLOW_ONSET,
        }.get(self)

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            PhaseKind.APPROACH: "http://aicor.knowledge/ontologies/pouring-action.owl",
            PhaseKind.RETURN_UPRIGHT: "http://aicor.knowledge/ontologies/pouring-action.owl",
            PhaseKind.STEADY_POUR: "http://aicor.knowledge/ontologies/pouring-action.owl",
            PhaseKind.TILT_TO_FLOW_ONSET: "http://aicor.knowledge/ontologies/pouring-action.owl",
            PhaseKind.WITHDRAW: "http://aicor.knowledge/ontologies/pouring-action.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class TerminalPhase(action_description_core.PhaseSpecification):
    """
    A phase with no outgoing transitions within its phase structure.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#TerminalPhase",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class FailedTerminalPhase(TerminalPhase):
    """
    Terminal disposition marked failed by the model; reaching it is not asserted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#FailedTerminalPhase",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PhaseTransition(action_description_core.ActionComponent):
    """
    Directed transition specification with an explicit guard. Does not assert a transition occurred.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseTransition",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#fromPhase",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#guardCondition",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#toPhase",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    from_phase: action_description_core.PhaseSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#fromPhase",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Source phase.
    """

    guard_condition: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#guardCondition",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Condition whose truth makes this transition a candidate; no priority or execution is implied.
    """

    to_phase: action_description_core.PhaseSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#toPhase",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Target phase.
    """


@dataclass(eq=False, kw_only=True)
class FailureTransition(PhaseTransition):
    """
    Progression to a failure disposition; may depend on explicit negative evidence.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#FailureTransition",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class OrdinaryTransition(PhaseTransition):
    """
    Normal progression between phases.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#OrdinaryTransition",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PhaseStructure(action_description_core.ActionComponent):
    """
    A finite graph describing action phases and guarded transitions; not an execution episode or scheduler.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseStructure",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#hasMemberPhase",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#initialPhase",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    has_member_phase: list[action_description_core.PhaseSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#hasMemberPhase",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Phases in this graph; shared phase specifications are permitted.
    """

    has_transition: list[PhaseTransition] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#hasTransition",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/phases-transitions.owl#PhaseTransition",
        ).as_dict(),
    )
    """
    Transitions owned by this graph.
    """

    initial_phase: action_description_core.PhaseSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#initialPhase",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    Exactly one initial phase in the validation profile.
    """


@dataclass(eq=False, kw_only=True)
class RecoveryPhase(action_description_core.PhaseSpecification):
    """
    Phase describing recovery, without executing a recovery controller.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#RecoveryPhase",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class RecoveryTransition(PhaseTransition):
    """
    Recovery or retry path. No retry budget is inferred.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#RecoveryTransition",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class SuccessfulTerminalPhase(TerminalPhase):
    """
    Terminal disposition marked successful by the model; reaching it is not asserted.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/phases-transitions.owl#SuccessfulTerminalPhase",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class EntryConditionProperty(ObjectPropertyDescriptor):
    """
    Declared phase-entry requirement; guard assessment alone does not enforce it.
    """


@dataclass(kw_only=True, eq=False)
class ExitConditionProperty(ObjectPropertyDescriptor):
    """
    Declared phase-completion requirement.
    """


@dataclass(kw_only=True, eq=False)
class ExpectedOutcomeProperty(ObjectPropertyDescriptor):
    """
    Intended outcome using the existing conditions/outcomes module.
    """


@dataclass(kw_only=True, eq=False)
class FromPhaseProperty(ObjectPropertyDescriptor):
    """
    Source phase.
    """


@dataclass(kw_only=True, eq=False)
class GuardConditionProperty(ObjectPropertyDescriptor):
    """
    Condition whose truth makes this transition a candidate; no priority or execution is implied.
    """


@dataclass(kw_only=True, eq=False)
class HasMemberPhaseProperty(ObjectPropertyDescriptor):
    """
    Phases in this graph; shared phase specifications are permitted.
    """


@dataclass(kw_only=True, eq=False)
class HasPhaseStructureProperty(action_description_core.HasComponentProperty):
    """
    Links a shared action description to a phase graph.
    """


@dataclass(kw_only=True, eq=False)
class HasTransitionProperty(ObjectPropertyDescriptor):
    """
    Transitions owned by this graph.
    """


@dataclass(kw_only=True, eq=False)
class InitialPhaseProperty(ObjectPropertyDescriptor):
    """
    Exactly one initial phase in the validation profile.
    """


@dataclass(kw_only=True, eq=False)
class InvariantConditionProperty(ObjectPropertyDescriptor):
    """
    Condition intended to hold during a phase; observations do not prove continuous validity.
    """


@dataclass(kw_only=True, eq=False)
class ToPhaseProperty(ObjectPropertyDescriptor):
    """
    Target phase.
    """


# %% descriptor attachments

action_description_core.PhaseSpecification.entry_condition = EntryConditionProperty(
    domain=action_description_core.PhaseSpecification, field_name="entry_condition"
)
action_description_core.PhaseSpecification.exit_condition = ExitConditionProperty(
    domain=action_description_core.PhaseSpecification, field_name="exit_condition"
)
action_description_core.PhaseSpecification.expected_outcome = ExpectedOutcomeProperty(
    domain=action_description_core.PhaseSpecification, field_name="expected_outcome"
)
PhaseTransition.from_phase = FromPhaseProperty(
    domain=PhaseTransition, field_name="from_phase"
)
PhaseTransition.guard_condition = GuardConditionProperty(
    domain=PhaseTransition, field_name="guard_condition"
)
PhaseStructure.has_member_phase = HasMemberPhaseProperty(
    domain=PhaseStructure, field_name="has_member_phase"
)
action_description_core.ActionDescription.has_phase_structure = (
    HasPhaseStructureProperty(
        domain=action_description_core.ActionDescription,
        field_name="has_phase_structure",
    )
)
PhaseStructure.has_transition = HasTransitionProperty(
    domain=PhaseStructure, field_name="has_transition"
)
PhaseStructure.initial_phase = InitialPhaseProperty(
    domain=PhaseStructure, field_name="initial_phase"
)
action_description_core.PhaseSpecification.invariant_condition = (
    InvariantConditionProperty(
        domain=action_description_core.PhaseSpecification,
        field_name="invariant_condition",
    )
)
PhaseTransition.to_phase = ToPhaseProperty(
    domain=PhaseTransition, field_name="to_phase"
)
