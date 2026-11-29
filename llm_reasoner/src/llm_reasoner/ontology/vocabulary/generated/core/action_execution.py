"""
Executed actions: a run of a plan step is an action of the foundational ontology, and the situation it occurs in satisfies the descriptions of what was done. The counterpart of the description core, whose descriptions stay world-independent.

Generated from ``action-execution.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty
from typing_extensions import TYPE_CHECKING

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

if TYPE_CHECKING:
    from llm_reasoner.ontology.vocabulary.generated.planning import failure_diagnosis

# %% value partitions


class DetectedEventKind(OpenValuePartition):
    """
    What happens to an object in an event: the kind of an event detected in an episode, and of an event a description expects at the boundary between two phases.
    """

    CONTACT_ENDED = (
        "http://aicor.knowledge/ontologies/action-execution.owl#ContactEnded"
    )
    """
    The object stopped touching another.
    """

    CONTACT_STARTED = (
        "http://aicor.knowledge/ontologies/action-execution.owl#ContactStarted"
    )
    """
    The object started to touch another.
    """

    FLOW_ENDED = "http://aicor.knowledge/ontologies/action-execution.owl#FlowEnded"
    """
    No more content of the object flowed out of it.
    """

    FLOW_STARTED = "http://aicor.knowledge/ontologies/action-execution.owl#FlowStarted"
    """
    Content of the object started to flow out of it.
    """

    INSERTED = "http://aicor.knowledge/ontologies/action-execution.owl#Inserted"
    """
    The object was put into others through an opening.
    """

    PICKED_UP = "http://aicor.knowledge/ontologies/action-execution.owl#PickedUp"
    """
    The object was grasped and taken off what it rested on.
    """

    PLACED = "http://aicor.knowledge/ontologies/action-execution.owl#Placed"
    """
    The object was put down on another.
    """

    ROTATION_ENDED = (
        "http://aicor.knowledge/ontologies/action-execution.owl#RotationEnded"
    )
    """
    The object stopped turning.
    """

    ROTATION_STARTED = (
        "http://aicor.knowledge/ontologies/action-execution.owl#RotationStarted"
    )
    """
    The object started to turn.
    """

    SPILLED = "http://aicor.knowledge/ontologies/action-execution.owl#Spilled"
    """
    Content that flowed out of the object missed what it was to flow into, told once the flow had ended.
    """

    TILT_ENDED = "http://aicor.knowledge/ontologies/action-execution.owl#TiltEnded"
    """
    The object stood upright again.
    """

    TILT_STARTED = "http://aicor.knowledge/ontologies/action-execution.owl#TiltStarted"
    """
    The object started to lean away from upright.
    """

    TRANSLATION_ENDED = (
        "http://aicor.knowledge/ontologies/action-execution.owl#TranslationEnded"
    )
    """
    The object stopped changing its place.
    """

    TRANSLATION_STARTED = (
        "http://aicor.knowledge/ontologies/action-execution.owl#TranslationStarted"
    )
    """
    The object started to change its place.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            DetectedEventKind.CONTACT_ENDED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.CONTACT_STARTED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.FLOW_ENDED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.FLOW_STARTED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.INSERTED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.PICKED_UP: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.PLACED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.ROTATION_ENDED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.ROTATION_STARTED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.SPILLED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.TILT_ENDED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.TILT_STARTED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.TRANSLATION_ENDED: "http://aicor.knowledge/ontologies/action-execution.owl",
            DetectedEventKind.TRANSLATION_STARTED: "http://aicor.knowledge/ontologies/action-execution.owl",
        }[self]


class ExecutionOutcome(OpenValuePartition):
    """
    How a run ended, as the executing system reported it.
    """

    FAILED = "http://aicor.knowledge/ontologies/action-execution.owl#Failed"
    """
    The run ended because it could not continue; cramph's FAILED.
    """

    INTERRUPTED = "http://aicor.knowledge/ontologies/action-execution.owl#Interrupted"
    """
    The run was stopped from outside before it ended by itself, which judges neither success nor failure; cramph's INTERRUPTED.
    """

    SUCCEEDED = "http://aicor.knowledge/ontologies/action-execution.owl#Succeeded"
    """
    The run ended because it reached what it was for; cramph's SUCCEEDED.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            ExecutionOutcome.FAILED: "http://aicor.knowledge/ontologies/action-execution.owl",
            ExecutionOutcome.INTERRUPTED: "http://aicor.knowledge/ontologies/action-execution.owl",
            ExecutionOutcome.SUCCEEDED: "http://aicor.knowledge/ontologies/action-execution.owl",
        }[self]


class RecordingKind(OpenValuePartition):
    """
    What the values of a recording are.
    """

    CONTACTS = "http://aicor.knowledge/ontologies/action-execution.owl#Contacts"
    """
    The normal force between two bodies, zero while they do not touch.
    """

    IMAGES = "http://aicor.knowledge/ontologies/action-execution.owl#Images"
    """
    The images one camera took.
    """

    POSES = "http://aicor.knowledge/ontologies/action-execution.owl#Poses"
    """
    The pose of one individual in the root of its world.
    """

    WORLD_STATES = "http://aicor.knowledge/ontologies/action-execution.owl#WorldStates"
    """
    The state of every degree of freedom of a world, with its derivatives.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            RecordingKind.CONTACTS: "http://aicor.knowledge/ontologies/action-execution.owl",
            RecordingKind.IMAGES: "http://aicor.knowledge/ontologies/action-execution.owl",
            RecordingKind.POSES: "http://aicor.knowledge/ontologies/action-execution.owl",
            RecordingKind.WORLD_STATES: "http://aicor.knowledge/ontologies/action-execution.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class ArgumentFiller(DescriptionEntity):
    """
    The part of a state in which one individual fills one argument of the state's relation, for as long as the state holds.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#ArgumentFiller",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Classification",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#filledBy",
                    quantifier=Quantifier.EXACTLY,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity"
                    ),
                    cardinality=1,
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#fillsArgument",
                    quantifier=Quantifier.EXACTLY,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Concept"
                    ),
                    cardinality=1,
                ),
            ),
            definition=None,
        )

    filled_by: DescriptionEntity | ConceptReference | ExternalIndividual | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#filledBy",
            functional=True,
            linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
        ).as_dict(),
    )
    """
    The world individual filling the argument while the state holds.
    """

    fills_argument: ConceptReference | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#fillsArgument",
            functional=True,
            linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Concept",
        ).as_dict(),
    )
    """
    The argument definition, one position of the state's relation, that is filled.
    """


@dataclass(eq=False, kw_only=True)
class DetectedEvent(DescriptionEntity):
    """
    Something that was detected to happen to an object in an episode, at one moment of it: the moment it was detected, which may be shortly after it happened.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#DetectedEvent",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Event",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#detectedEventKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-execution.owl#DetectedEventKind"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#happenedTo",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Object"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasTimeInterval",
                    quantifier=Quantifier.EXACTLY,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#TimeInterval"
                    ),
                    cardinality=1,
                ),
            ),
            definition=None,
        )

    detected_event_kind: DetectedEventKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#detectedEventKind",
            functional=True,
        ).as_dict(),
    )
    """
    What happened.
    """

    happened_to: DescriptionEntity | ConceptReference | ExternalIndividual | None = (
        field(
            default=None,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/action-execution.owl#happenedTo",
                functional=True,
                linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
            ).as_dict(),
        )
    )
    """
    The object it happened to: the one that moved, was picked up, placed or inserted.
    """

    has_destination: list[DescriptionEntity | ConceptReference | ExternalIndividual] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/action-execution.owl#hasDestination",
                functional=False,
                linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
            ).as_dict(),
        )
    )
    """
    An object the one it happened to was placed on or inserted into.
    """

    has_measured_value: list[ExternalIndividual] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#hasMeasuredValue",
            functional=False,
            linked_range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#QuantityValue",
        ).as_dict(),
    )
    """
    A value of a quantity measured in the run or in one of its phases.
    """


@dataclass(eq=False, kw_only=True)
class Execution(DescriptionEntity):
    """
    The setting of something a robot carried out, which ended in one way and is recorded by evidence.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#Execution",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Situation",
            ),
            restrictions=(),
            definition=None,
        )

    ended_as: ExecutionOutcome | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#endedAs",
            functional=True,
        ).as_dict(),
    )
    """
    How what was carried out ended.
    """

    is_recorded_by: list[action_description_core.EvidenceRecord] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#isRecordedBy",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EvidenceRecord",
        ).as_dict(),
    )
    """
    A record of how this execution was obtained: its evidence kind tells a simulated run from one observed on a robot, and its source is the recording of the run.
    """

    failed_with: list[failure_diagnosis.FailureKind] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#failedWith",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/failure-diagnosis.owl#FailureKind",
        ).as_dict(),
    )
    """
    The kind of failure this execution ended in.
    """


@dataclass(eq=False, kw_only=True)
class Episode(Execution):
    """
    The setting of one run of a whole plan: the situations of the plan steps that started are parts of it. It may have none, since a plan can fail before its first step starts.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#Episode",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#startedAt",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#dateTime"),
                ),
            ),
            definition=None,
        )

    has_recording: list[Recording] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#hasRecording",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-execution.owl#Recording",
        ).as_dict(),
    )
    """
    A recording of what the robot and the world did in the episode.
    """

    started_at: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#startedAt",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#dateTime",
        ).as_dict(),
    )
    """
    The date and time at which the episode started. Its runs, phases and recordings are timed in seconds from then.
    """


@dataclass(eq=False, kw_only=True)
class ExecutionSituation(Execution):
    """
    The setting of one run of a plan step: it includes the run and satisfies the plan step and a description of the action the run carries out.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#ExecutionSituation",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Situation",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#includesAction",
                    quantifier=Quantifier.EXACTLY,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Action"
                    ),
                    cardinality=1,
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#satisfies",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#satisfies",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Plan"
                    ),
                ),
            ),
            definition=None,
        )

    held_criterion: list[action_description_core.ConditionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#heldCriterion",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    A success or failure criterion of a satisfied description that was evaluated for the run and held when it ended.
    """

    satisfies: list[action_description_core.ActionDescription] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#satisfies",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionDescription",
        ).as_dict(),
    )
    """
    The linked ontology property http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#satisfies.
    """


@dataclass(eq=False, kw_only=True)
class PhaseOccurrence(DescriptionEntity):
    """
    An event that is part of a run and occurs as one phase of a description of the action the run carries out.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#PhaseOccurrence",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Event",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#occursAs",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isPartOf",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Action"
                    ),
                ),
            ),
            definition=None,
        )

    has_measured_value: list[ExternalIndividual] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#hasMeasuredValue",
            functional=False,
            linked_range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#QuantityValue",
        ).as_dict(),
    )
    """
    A value of a quantity measured in the run or in one of its phases.
    """

    occurs_as: action_description_core.PhaseSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#occursAs",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#PhaseSpecification",
        ).as_dict(),
    )
    """
    The phase specification describing this occurrence.
    """


@dataclass(eq=False, kw_only=True)
class Recording(DescriptionEntity):
    """
    Values of one kind recorded of individuals of the world through an episode, each with its time. The values are kept outside the ontology, under the recording's name.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#Recording",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#recordingKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-execution.owl#RecordingKind"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#recordsEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity"
                    ),
                ),
            ),
            definition=None,
        )

    recording_kind: RecordingKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#recordingKind",
            functional=True,
        ).as_dict(),
    )
    """
    What the recorded values are.
    """

    records_entity: list[DescriptionEntity | ConceptReference | ExternalIndividual] = (
        field(
            default_factory=list,
            metadata=PropertyTerm(
                iri="http://aicor.knowledge/ontologies/action-execution.owl#recordsEntity",
                functional=False,
                linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Entity",
            ).as_dict(),
        )
    )
    """
    An individual of the world the values are of: the body that moved, each of the bodies that touched, or the camera that took the images.
    """

    sha256: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Sha256
    """


@dataclass(eq=False, kw_only=True)
class State(DescriptionEntity):
    """
    A relation holding of the individuals filling its arguments over one time interval: a classification by the relation, indexed by that interval.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#State",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Classification",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#hasArgumentFiller",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-execution.owl#ArgumentFiller"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-execution.owl#holdingRelation",
                    quantifier=Quantifier.EXACTLY,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Concept"
                    ),
                    cardinality=1,
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#includesTime",
                    quantifier=Quantifier.EXACTLY,
                    filler=NamedClass(
                        iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#TimeInterval"
                    ),
                    cardinality=1,
                ),
            ),
            definition=None,
        )

    has_argument_filler: list[ArgumentFiller] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#hasArgumentFiller",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-execution.owl#ArgumentFiller",
        ).as_dict(),
    )
    """
    An argument of the state's relation together with the individual filling it.
    """

    holding_relation: ConceptReference | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#holdingRelation",
            functional=True,
            linked_range_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Concept",
        ).as_dict(),
    )
    """
    The relation definition that holds in the state.
    """


@dataclass(eq=False, kw_only=True)
class Trial(Episode):
    """
    An episode carried out in a copy of the world, to judge what is proposed before any of it is carried out in the world itself. It tells what the proposal would bring about, not what the robot did.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/action-execution.owl#Trial",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class HasArgumentFillerProperty(ObjectPropertyDescriptor):
    """
    An argument of the state's relation together with the individual filling it.
    """


@dataclass(kw_only=True, eq=False)
class HasRecordingProperty(ObjectPropertyDescriptor):
    """
    A recording of what the robot and the world did in the episode.
    """


@dataclass(kw_only=True, eq=False)
class SatisfiesProperty(ObjectPropertyDescriptor):
    """
    The linked ontology property http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#satisfies.
    """


@dataclass(kw_only=True, eq=False)
class HeldCriterionProperty(ObjectPropertyDescriptor):
    """
    A success or failure criterion of a satisfied description that was evaluated for the run and held when it ended.
    """


@dataclass(kw_only=True, eq=False)
class IsRecordedByProperty(ObjectPropertyDescriptor):
    """
    A record of how this execution was obtained: its evidence kind tells a simulated run from one observed on a robot, and its source is the recording of the run.
    """


@dataclass(kw_only=True, eq=False)
class OccursAsProperty(ObjectPropertyDescriptor):
    """
    The phase specification describing this occurrence.
    """


# %% descriptor attachments

State.has_argument_filler = HasArgumentFillerProperty(
    domain=State, field_name="has_argument_filler"
)
Episode.has_recording = HasRecordingProperty(domain=Episode, field_name="has_recording")
ExecutionSituation.held_criterion = HeldCriterionProperty(
    domain=ExecutionSituation, field_name="held_criterion"
)
Execution.is_recorded_by = IsRecordedByProperty(
    domain=Execution, field_name="is_recorded_by"
)
PhaseOccurrence.occurs_as = OccursAsProperty(
    domain=PhaseOccurrence, field_name="occurs_as"
)
ExecutionSituation.satisfies = SatisfiesProperty(
    domain=ExecutionSituation, field_name="satisfies"
)
