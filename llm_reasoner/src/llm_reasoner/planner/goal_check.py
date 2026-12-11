"""
How far an activity is done in one home: for the activity and for each set of things it
gives a person or a place, which slots a thing of the home fills so that the stated
conditions hold, and which are still open.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ConditionSpecification,
    EntitySpecification,
)
from llm_reasoner.ontology.vocabulary.generated.perspectives.frame_perspective import (
    FrameDefinition,
    SlotDefinition,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    AtomicCondition,
    BooleanExpression,
    Disjunction,
    Negation,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    RelationDefinition,
)
from llm_reasoner.ontology.vocabulary.terms import ConceptReference
from llm_reasoner.planner.activity import ActivityStereotype
from llm_reasoner.planner.exceptions import (
    ActivityWithoutOneFrame,
    SlotKeyNotInFrame,
)
from llm_reasoner.planner.home_kinds import HomeKinds


# %% the outcome of a condition
class ConditionOutcome(StrEnum):
    """
    What asking a home whether a condition holds comes to.
    """

    HOLDS = "holds"
    """
    The condition holds.
    """

    DOES_NOT_HOLD = "does_not_hold"
    """
    The condition does not hold.
    """

    CANNOT_BE_JUDGED = "cannot_be_judged"
    """
    The home cannot tell: a relation has no computation, or a thing is not there.
    """

    @property
    def opposite(self) -> ConditionOutcome:
        """
        The outcome of the condition saying the contrary.
        """
        return {
            ConditionOutcome.HOLDS: ConditionOutcome.DOES_NOT_HOLD,
            ConditionOutcome.DOES_NOT_HOLD: ConditionOutcome.HOLDS,
            ConditionOutcome.CANNOT_BE_JUDGED: ConditionOutcome.CANNOT_BE_JUDGED,
        }[self]

    @classmethod
    def combine_all(cls, *, outcomes: Sequence[ConditionOutcome]) -> ConditionOutcome:
        """
        :param outcomes: The outcomes of conditions that all have to hold.
        :return: Whether they all hold: not when one does not, and it cannot be judged
            when none fails but one cannot be judged.
        """
        if cls.DOES_NOT_HOLD in outcomes:
            return cls.DOES_NOT_HOLD
        if cls.CANNOT_BE_JUDGED in outcomes:
            return cls.CANNOT_BE_JUDGED
        return cls.HOLDS

    @classmethod
    def combine_any(cls, *, outcomes: Sequence[ConditionOutcome]) -> ConditionOutcome:
        """
        :param outcomes: The outcomes of conditions of which one has to hold.
        :return: Whether one holds: yes when one does, and it cannot be judged when
            none holds but one cannot be judged.
        """
        if cls.HOLDS in outcomes:
            return cls.HOLDS
        if cls.CANNOT_BE_JUDGED in outcomes:
            return cls.CANNOT_BE_JUDGED
        return cls.DOES_NOT_HOLD


# %% the home asked
@dataclass(kw_only=True)
class HomeToCheck(ABC):
    """
    A home as the check asks it: which things it holds of a kind, and whether a
    relation holds of given things now.
    """

    @abstractmethod
    def things_of_kind(self, *, kind: str) -> list[str]:
        """
        :param kind: The name the home gives a kind of thing.
        :return: The names of the things of that kind, in an order that stays the same.
        """

    @abstractmethod
    def relation_outcome(
        self, *, relation: RelationDefinition, things: list[str]
    ) -> ConditionOutcome:
        """
        :param relation: A relation.
        :param things: The names of the things asked about, in the order of the
            relation's arguments.
        :return: Whether the relation holds of the things now.
        """


# %% what a check finds
class SlotState(StrEnum):
    """
    How a slot stands in a home.
    """

    LAID = "laid"
    """
    A thing of the home fills the slot and every condition locating it holds.
    """

    OPEN = "open"
    """
    Nothing fills the slot yet.
    """

    LEFT_OUT = "left_out"
    """
    The home fills the slot with nothing, so it is not to be filled.
    """


class OpenReason(StrEnum):
    """
    Why a slot is open.
    """

    NO_KIND_STATED = "no_kind_stated"
    """
    Nothing says which kind of thing of the home fills the slot.
    """

    NOTHING_OF_ITS_KIND = "nothing_of_its_kind"
    """
    The home holds no thing of the slot's kinds that is not laid elsewhere.
    """

    LOCATED_BY_SOMETHING_NOT_LAID = "located_by_something_not_laid"
    """
    The thing is located by another thing that is not laid yet.
    """

    CANNOT_BE_JUDGED = "cannot_be_judged"
    """
    The home cannot tell whether a thing of the slot's kinds lies as stated.
    """

    NOTHING_IN_PLACE = "nothing_in_place"
    """
    No thing of the slot's kinds lies as stated.
    """


@dataclass(frozen=True, kw_only=True)
class SlotCheck:
    """
    How one slot stands in a home.
    """

    slot: SlotDefinition
    """
    The slot.
    """

    kinds: tuple[str, ...]
    """
    The kinds of thing of the home that fill the slot.
    """

    located_by: tuple[str, ...]
    """
    The keys of the slots of the same frame whose things the slot's thing is located
    by, which have to be laid before it.
    """

    is_needed: bool
    """
    Whether the frame is not done without the slot filled.
    """

    state: SlotState
    """
    How the slot stands.
    """

    filled_by: str | None
    """
    The name of the thing filling a laid slot.
    """

    open_reason: OpenReason | None
    """
    Why an open slot is open.
    """

    @property
    def slot_key(self) -> str:
        """
        The key of the slot.
        """
        return self.slot.slot_key


@dataclass(frozen=True, kw_only=True)
class FrameCheck:
    """
    How the slots of one frame stand in a home.
    """

    frame_label: str
    """
    What the frame stands for, in words.
    """

    slots: list[SlotCheck]
    """
    The slots a thing fills, in the order the frame lists them.
    """

    @property
    def is_done(self) -> bool:
        """
        Whether every needed slot is laid.
        """
        return all(
            slot.state is SlotState.LAID for slot in self.slots if slot.is_needed
        )

    def slot_check(self, *, slot_key: str) -> SlotCheck:
        """
        :param slot_key: The key of a slot of the frame.
        :return: How that slot stands.
        :raises SlotKeyNotInFrame: When the frame has no slot of that key.
        """
        for slot in self.slots:
            if slot.slot_key == slot_key:
                return slot
        raise SlotKeyNotInFrame(
            slot_key=slot_key,
            frame_label=self.frame_label,
            slot_keys=[slot.slot_key for slot in self.slots],
        )


@dataclass(frozen=True, kw_only=True)
class GoalCheck:
    """
    How far an activity is done in a home.
    """

    activity: FrameCheck
    """
    How what the activity needs once stands.
    """

    sets: list[FrameCheck]
    """
    How each set of things the activity gives a person or a place stands.
    """

    @property
    def is_done(self) -> bool:
        """
        Whether what the activity needs once and every set is done.
        """
        return self.activity.is_done and all(each.is_done for each in self.sets)

    def frame_check(self, *, set_number: int | None) -> FrameCheck:
        """
        :param set_number: Which set, counted from zero; ``None`` for what the activity
            needs once.
        :return: How the slots of that frame stand.
        """
        if set_number is None:
            return self.activity
        return self.sets[set_number]


# %% the frames as one home fills them
@dataclass(frozen=True, kw_only=True)
class SlotInHome:
    """
    A slot of a frame with what the home fills it with.
    """

    slot: SlotDefinition
    """
    The slot.
    """

    kinds: tuple[str, ...]
    """
    The kinds of thing of the home that fill it.
    """

    is_left_out: bool
    """
    Whether the home fills it with nothing.
    """

    @property
    def entity(self) -> EntitySpecification:
        """
        What conditions name the filler of the slot by.
        """
        return self.slot.stands_for_role.has_entity_specification

    @property
    def is_needed(self) -> bool:
        """
        Whether the frame is not done without the slot filled.
        """
        return not self.is_left_out and (self.slot.minimum_count or 0) >= 1


@dataclass(frozen=True, kw_only=True)
class HomeFrames:
    """
    The frames of an activity's description with what one home changes of them.
    """

    stereotype: ActivityStereotype
    """
    The description of the activity as written for the home.
    """

    def frame_of_the_activity(self) -> FrameDefinition:
        """
        :return: The frame of the activity as a whole: the one that specialises no
            frame and fills no slot of another.
        :raises ActivityWithoutOneFrame: When the description holds no such frame or
            several.
        """
        general = [frame for frame in self._frames() if frame.parent_frame is None]
        filling_a_slot = {
            id(slot.filler_frame) for frame in general for slot in frame.has_slot
        }
        whole = [frame for frame in general if id(frame) not in filling_a_slot]
        if len(whole) != 1:
            raise ActivityWithoutOneFrame(
                activity=self.stereotype.activity, frame_count=len(whole)
            )
        return whole[0]

    def slots_filled_by_things(self, *, frame: FrameDefinition) -> list[SlotInHome]:
        """
        :param frame: A frame of the activity in general.
        :return: Its slots that stand for a kind of thing, each with what the home
            fills it with.
        """
        overrides = {
            id(slot): override
            for home_frame in self._frames()
            if home_frame.parent_frame is frame
            for override in home_frame.has_override
            for slot in override.overrides_slot
        }
        return [
            SlotInHome(
                slot=slot,
                kinds=tuple(
                    HomeKinds.kind_name(concept=replacement)
                    for replacement in overrides[id(slot)].replacement_entity
                    if isinstance(replacement, ConceptReference)
                )
                if id(slot) in overrides
                else (),
                is_left_out=id(slot) in overrides
                and bool(overrides[id(slot)].suppress_default),
            )
            for slot in frame.has_slot
            if slot.stands_for_role is not None
        ]

    def _frames(self) -> list[FrameDefinition]:
        """
        :return: Every frame the description holds, in the order it holds them.
        """
        return [
            perspective
            for perspective in self.stereotype.description.has_perspective
            if isinstance(perspective, FrameDefinition)
        ]


# %% laying the slots of one frame
@dataclass(frozen=True, kw_only=True)
class LaidFrame:
    """
    What laying the slots of one frame in a home comes to.
    """

    check: FrameCheck
    """
    How the slots stand.
    """

    things_by_entity: dict[int, str]
    """
    The name of the thing laid for an entity specification, keyed by the
    specification's identity, with those laid outside the frame.
    """

    things_taken: frozenset[str]
    """
    The names of every thing laid so far, here and before.
    """

    laying: FrameLaying
    """
    The laying that came to this.
    """

    def slot_to_fill(self, *, slot_key: str) -> SlotToFill:
        """
        :param slot_key: The key of a slot of the frame that stands for a kind of
            thing.
        :return: What a thing has to meet to fill the slot, the other things laid as
            they are.
        :raises SlotKeyNotInFrame: When no slot of the frame that stands for a kind of
            thing has that key.
        """
        slot = next(
            (slot for slot in self.laying.slots if slot.slot.slot_key == slot_key), None
        )
        if slot is None:
            raise SlotKeyNotInFrame(
                slot_key=slot_key,
                frame_label=self.check.frame_label,
                slot_keys=[slot.slot.slot_key for slot in self.laying.slots],
            )
        others_laid = {
            entity: thing
            for entity, thing in self.things_by_entity.items()
            if entity != id(slot.entity)
        }
        supports = self.laying.entities_supporting(slot=slot)
        return SlotToFill(
            slot_key=slot_key,
            kinds=slot.kinds,
            locating_things=tuple(
                dict.fromkeys(
                    others_laid[id(entity)]
                    for entity in self.laying.entities_locating(slot=slot)
                    if id(entity) in others_laid
                    and not any(entity is support for support in supports)
                )
            ),
            supporting_thing=next(
                (
                    others_laid[id(support)]
                    for support in supports
                    if id(support) in others_laid
                ),
                None,
            ),
            slot=slot,
            laying=self.laying,
            others_laid=others_laid,
        )


@dataclass(frozen=True, kw_only=True)
class SlotToFill:
    """
    One slot of a laid frame as what a thing has to meet to fill it.
    """

    slot_key: str
    """
    The key of the slot.
    """

    kinds: tuple[str, ...]
    """
    The kinds of thing of the home that fill the slot.
    """

    locating_things: tuple[str, ...]
    """
    The names of the things laid that the slot's thing is located by, the thing it is
    said to rest on left out.
    """

    supporting_thing: str | None
    """
    The name of the thing laid that the slot's thing is said to rest on, if any.
    """

    slot: SlotInHome
    """
    The slot with what the home fills it with.
    """

    laying: FrameLaying
    """
    The laying of the frame the slot belongs to.
    """

    others_laid: Mapping[int, str]
    """
    The things laid for every other entity specification, keyed by its identity.
    """

    def would_be_filled_by(self, *, thing: str, home: HomeToCheck) -> bool:
        """
        :param thing: The name of a thing of the home.
        :param home: A home, such as one in which the thing lies elsewhere than now.
        :return: Whether every condition locating the slot's thing holds of the thing
            in that home, the other things laid as they are.
        """
        return replace(self.laying, home=home).lies_as_stated(
            slot=self.slot, thing=thing, laid=self.others_laid
        )


@dataclass(frozen=True, kw_only=True)
class LaidActivity:
    """
    What laying the frames of an activity in a home comes to.
    """

    activity: LaidFrame
    """
    The frame of what the activity needs once.
    """

    sets: list[LaidFrame]
    """
    The frame of each set of things the activity gives a person or a place.
    """

    @property
    def things_taken(self) -> frozenset[str]:
        """
        The names of every thing laid for a slot of the activity.
        """
        return (self.sets[-1] if self.sets else self.activity).things_taken

    def laid_frame(self, *, set_number: int | None) -> LaidFrame:
        """
        :param set_number: Which set, counted from zero; ``None`` for what the
            activity needs once.
        :return: The frame as laid.
        """
        if set_number is None:
            return self.activity
        return self.sets[set_number]


@dataclass(kw_only=True)
class FrameLaying:
    """
    Finds which things of a home fill the slots of one frame. A thing fills a slot only
    when every condition locating it holds, which needs the things it is located by to
    be laid too.
    """

    home: HomeToCheck
    """
    The home asked.
    """

    frame: FrameDefinition
    """
    The frame whose slots are laid.
    """

    slots: list[SlotInHome]
    """
    The slots of the frame that stand for a kind of thing.
    """

    conditions: list[ConditionSpecification]
    """
    The conditions that may locate the things of the slots: those the frame states and
    those stated on the frame it is a set of.
    """

    things_laid_outside: Mapping[int, str] = field(default_factory=dict)
    """
    The things laid for entity specifications outside the frame, such as the table.
    """

    things_taken: frozenset[str] = frozenset()
    """
    The names of the things laid before, which fill no further slot.
    """

    def laid(self) -> LaidFrame:
        """
        :return: The slots with what fills them, for the choice of things that fills
            the most slots.
        """
        laid = self._most_laid(
            remaining=self._slots_in_order(),
            laid=dict(self.things_laid_outside),
            taken=self.things_taken,
        )
        taken = self.things_taken | {
            laid[id(slot.entity)] for slot in self.slots if id(slot.entity) in laid
        }
        return LaidFrame(
            check=FrameCheck(
                frame_label=self.frame.label,
                slots=[
                    self._slot_check(slot=slot, laid=laid, taken=taken)
                    for slot in self.slots
                ],
            ),
            things_by_entity=laid,
            things_taken=frozenset(taken),
            laying=self,
        )

    # %% choosing things
    def _slots_in_order(self) -> list[SlotInHome]:
        """
        :return: The slots a kind of thing fills, each after the slots whose things it
            is located by, as far as the conditions allow.
        """
        waiting = [slot for slot in self.slots if slot.kinds]
        ordered: list[SlotInHome] = []
        while waiting:
            still_waiting = {id(slot.entity) for slot in waiting}
            ready = [
                slot
                for slot in waiting
                if not still_waiting
                & {id(entity) for entity in self.entities_locating(slot=slot)}
            ] or waiting
            ordered.extend(ready)
            waiting = [slot for slot in waiting if slot not in ready]
        return ordered

    def _most_laid(
        self,
        *,
        remaining: list[SlotInHome],
        laid: dict[int, str],
        taken: frozenset[str],
    ) -> dict[int, str]:
        """
        :param remaining: The slots still to lay, in order.
        :param laid: The things laid so far, by the identity of what names them.
        :param taken: The names of the things laid so far.
        :return: The things laid when the remaining slots are filled as far as they
            can be; the first choice that fills them all, without trying the others.
        """
        if not remaining:
            return laid
        slot, later = remaining[0], remaining[1:]
        every_slot_laid = len(laid) + len(remaining)
        most: dict[int, str] | None = None
        for thing in self._free_things(slot=slot, taken=taken):
            if not self.lies_as_stated(slot=slot, thing=thing, laid=laid):
                continue
            choice = self._most_laid(
                remaining=later,
                laid={**laid, id(slot.entity): thing},
                taken=taken | {thing},
            )
            if len(choice) == every_slot_laid:
                return choice
            if most is None or len(choice) > len(most):
                most = choice
        if most is None:
            return self._most_laid(remaining=later, laid=laid, taken=taken)
        return most

    def _free_things(self, *, slot: SlotInHome, taken: frozenset[str]) -> list[str]:
        """
        :return: The names of the things of the slot's kinds that are not laid yet.
        """
        return [
            thing
            for kind in slot.kinds
            for thing in self.home.things_of_kind(kind=kind)
            if thing not in taken
        ]

    def lies_as_stated(
        self, *, slot: SlotInHome, thing: str, laid: Mapping[int, str]
    ) -> bool:
        """
        :return: Whether every condition locating the slot's thing holds of the thing,
            given the things laid so far.
        """
        with_the_thing = {**laid, id(slot.entity): thing}
        return all(
            self._condition_outcome(condition=condition, laid=with_the_thing)
            is ConditionOutcome.HOLDS
            for condition in self._conditions_locating(slot=slot)
        )

    # %% reading conditions
    def _conditions_locating(self, *, slot: SlotInHome) -> list[ConditionSpecification]:
        """
        :return: The conditions of the frame that say where the slot's thing lies.
        """
        return [
            condition
            for condition in self.conditions
            if any(
                binding.binds_entity is slot.entity
                and binding.binds_argument
                is atom.has_pattern.uses_relation.located_argument
                for atom in self._atoms(expressions=condition.has_expression)
                for binding in atom.has_pattern.has_argument_binding
            )
        ]

    def entities_locating(self, *, slot: SlotInHome) -> list[EntitySpecification]:
        """
        :return: What the conditions locating the slot's thing locate it by: every
            other entity specification they name, less those of slots left out.
        """
        left_out = self._entities_left_out()
        return [
            binding.binds_entity
            for condition in self._conditions_locating(slot=slot)
            for atom in self._atoms(expressions=condition.has_expression)
            for binding in atom.has_pattern.has_argument_binding
            if binding.binds_entity is not slot.entity
            and id(binding.binds_entity) not in left_out
        ]

    def entities_supporting(self, *, slot: SlotInHome) -> list[EntitySpecification]:
        """
        :return: What the conditions locating the slot's thing say it rests on.
        """
        return [
            binding.binds_entity
            for condition in self._conditions_locating(slot=slot)
            for atom in self._atoms(expressions=condition.has_expression)
            if atom.has_pattern.uses_relation is RelationDefinition.SUPPORTS
            and any(
                binding.binds_entity is slot.entity
                and binding.binds_argument
                is RelationDefinition.SUPPORTS.located_argument
                for binding in atom.has_pattern.has_argument_binding
            )
            for binding in atom.has_pattern.has_argument_binding
            if binding.binds_entity is not slot.entity
        ]

    def _entities_left_out(self) -> set[int]:
        """
        :return: The identities of what names the fillers of the slots left out.
        """
        return {id(slot.entity) for slot in self.slots if slot.is_left_out}

    def _atoms(
        self, *, expressions: Sequence[BooleanExpression]
    ) -> list[AtomicCondition]:
        """
        :return: Every relation applied to entities within the expressions.
        """
        atoms: list[AtomicCondition] = []
        for expression in expressions:
            if isinstance(expression, AtomicCondition):
                atoms.append(expression)
                continue
            atoms.extend(self._atoms(expressions=expression.has_operand))
        return atoms

    def _condition_outcome(
        self, *, condition: ConditionSpecification, laid: Mapping[int, str]
    ) -> ConditionOutcome:
        """
        :return: Whether the condition holds of the things laid; what it says of a
            slot left out is not asked.
        """
        asked = [
            outcome
            for outcome in (
                self._expression_outcome(expression=expression, laid=laid)
                for expression in condition.has_expression
            )
            if outcome is not None
        ]
        return ConditionOutcome.combine_all(outcomes=asked)

    def _expression_outcome(
        self, *, expression: BooleanExpression, laid: Mapping[int, str]
    ) -> ConditionOutcome | None:
        """
        :return: Whether the expression holds of the things laid, or ``None`` when all
            it says is about slots left out.
        """
        if isinstance(expression, AtomicCondition):
            return self._atom_outcome(atom=expression, laid=laid)
        asked = [
            outcome
            for outcome in (
                self._expression_outcome(expression=operand, laid=laid)
                for operand in expression.has_operand
            )
            if outcome is not None
        ]
        if not asked:
            return None
        if isinstance(expression, Negation):
            return asked[0].opposite
        if isinstance(expression, Disjunction):
            return ConditionOutcome.combine_any(outcomes=asked)
        return ConditionOutcome.combine_all(outcomes=asked)

    def _atom_outcome(
        self, *, atom: AtomicCondition, laid: Mapping[int, str]
    ) -> ConditionOutcome | None:
        """
        :return: Whether the relation holds of the things laid for its entities:
            ``None`` when it names a slot left out, and it cannot be judged while one
            of its things is not laid.
        """
        bindings = sorted(
            atom.has_pattern.has_argument_binding,
            key=lambda binding: binding.binds_argument.argument_position,
        )
        if self._entities_left_out() & {id(each.binds_entity) for each in bindings}:
            return None
        things = [laid.get(id(binding.binds_entity)) for binding in bindings]
        if None in things:
            return ConditionOutcome.CANNOT_BE_JUDGED
        return self.home.relation_outcome(
            relation=atom.has_pattern.uses_relation, things=things
        )

    # %% reporting
    def _slot_check(
        self, *, slot: SlotInHome, laid: Mapping[int, str], taken: frozenset[str]
    ) -> SlotCheck:
        """
        :return: How the slot stands, given the things laid.
        """
        thing = laid.get(id(slot.entity))
        if slot.is_left_out:
            state, reason = SlotState.LEFT_OUT, None
        elif thing is not None:
            state, reason = SlotState.LAID, None
        else:
            state = SlotState.OPEN
            reason = self._open_reason(slot=slot, laid=laid, taken=taken)
        locating = {id(entity) for entity in self.entities_locating(slot=slot)}
        return SlotCheck(
            slot=slot.slot,
            kinds=slot.kinds,
            located_by=tuple(
                other.slot.slot_key
                for other in self.slots
                if id(other.entity) in locating
            ),
            is_needed=slot.is_needed,
            state=state,
            filled_by=thing,
            open_reason=reason,
        )

    def _open_reason(
        self, *, slot: SlotInHome, laid: Mapping[int, str], taken: frozenset[str]
    ) -> OpenReason:
        """
        :return: Why nothing fills the slot.
        """
        if not slot.kinds:
            return OpenReason.NO_KIND_STATED
        free = self._free_things(slot=slot, taken=taken)
        if not free:
            return OpenReason.NOTHING_OF_ITS_KIND
        if any(id(entity) not in laid for entity in self.entities_locating(slot=slot)):
            return OpenReason.LOCATED_BY_SOMETHING_NOT_LAID
        outcomes = [
            self._condition_outcome(
                condition=condition, laid={**laid, id(slot.entity): thing}
            )
            for thing in free
            for condition in self._conditions_locating(slot=slot)
        ]
        if ConditionOutcome.CANNOT_BE_JUDGED in outcomes:
            return OpenReason.CANNOT_BE_JUDGED
        return OpenReason.NOTHING_IN_PLACE


# %% the check
@dataclass(kw_only=True)
class GoalChecker:
    """
    Checks how far an activity is done in a home, from the description written for
    that home.
    """

    home: HomeToCheck
    """
    The home asked.
    """

    def check(self, *, stereotype: ActivityStereotype) -> GoalCheck:
        """
        :param stereotype: The description of an activity as written for the home.
        :return: How what the activity needs once stands, and how each set of things
            stands, one set for each filler its slot needs.
        :raises ActivityWithoutOneFrame: When the description holds no frame for the
            activity as a whole, or several.
        """
        laid = self.laid_frames(stereotype=stereotype)
        return GoalCheck(
            activity=laid.activity.check, sets=[each.check for each in laid.sets]
        )

    def laid_frames(self, *, stereotype: ActivityStereotype) -> LaidActivity:
        """
        :param stereotype: The description of an activity as written for the home.
        :return: The frame of what the activity needs once and the frame of each set,
            one set for each filler its slot needs, as the home's things lay them.
        :raises ActivityWithoutOneFrame: When the description holds no frame for the
            activity as a whole, or several.
        """
        frames = HomeFrames(stereotype=stereotype)
        whole = frames.frame_of_the_activity()
        activity = FrameLaying(
            home=self.home,
            frame=whole,
            slots=frames.slots_filled_by_things(frame=whole),
            conditions=list(whole.filler_condition),
        ).laid()
        sets: list[LaidFrame] = []
        taken = activity.things_taken
        for slot in whole.has_slot:
            if slot.filler_frame is None:
                continue
            for _ in range(slot.minimum_count or 0):
                one_set = FrameLaying(
                    home=self.home,
                    frame=slot.filler_frame,
                    slots=frames.slots_filled_by_things(frame=slot.filler_frame),
                    conditions=[
                        *slot.filler_frame.filler_condition,
                        *whole.filler_condition,
                    ],
                    things_laid_outside=activity.things_by_entity,
                    things_taken=taken,
                ).laid()
                taken = one_set.things_taken
                sets.append(one_set)
        return LaidActivity(activity=activity, sets=sets)
