"""
What can be looked up in the digital twin after an action, and what the simulation can
and cannot show.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from coraplex.querying.predicates import GripperHolds
from kr_systems.knowledge_core import NOT_KNOWN, NotKnown
from kr_systems.knowledge_core.happenings import Happening
from krrood.entity_query_language.factories import entity, variable
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
)
from typing_extensions import Any, Callable, Sequence
from kr_systems.world_agent import (
    FillLevelGainSince,
    HasMovedSince,
    IsUpright,
    OpeningOf,
    RiseSince,
    Snapshot,
    StandsOn,
    TiltOf,
    WorldAgent,
)

from kr_systems.coordinator_oo import Measure, Observation, Option, Result, Source, Step


class Observable(StrEnum):
    """
    The sorts of things that a source can show or not.
    """

    PLACE = "place"
    """
    Where something is, and what holds it.
    """

    POSTURE = "posture"
    """
    Whether something is upright.
    """

    LIQUID = "liquid"
    """
    How much is in something.
    """

    FORCE = "force"
    """
    How hard something is pressed, which is what tells whether a speed was right.
    """


def simulation_without_forces() -> Source:
    """
    :return: CRAM's simulation. It shows where things are. It cannot show that something
        was too fast, slipped or was squeezed.
    """
    shown = {Observable.PLACE, Observable.POSTURE, Observable.LIQUID}
    return Source(
        name="CRAM's simulation without forces",
        shows=frozenset(shown),
        is_simulation=True,
    )


def hand_that_holds(*, thing: HasRootBody, world: WorldAgent) -> Arm | None:
    """
    :return: The arm of a robot in the world that has a thing in its gripper, if any.
    """
    robots = world.world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )
    arm = variable(Arm, domain=[arm for robot in robots for arm in robot.all_arms])
    holds = GripperHolds(end_effector=arm.end_effector, body=thing.root)
    found = world.ask(entity(arm).where(holds), asked_by="coordinator")
    return next(iter(found.holds), None)


@dataclass(eq=False, kw_only=True)
class WorldBefore:
    """
    What the world was like before an action, to tell afterwards what has become of it.

    It offers the same measures for every action: what the world can show. Which of it
    has to be so after a certain action, and which not, is not said here.
    """

    world: WorldAgent
    """
    Whoever is asked about the world.
    """

    thing: HasRootBody
    """
    What the action is about.
    """

    goal: str | None
    """
    The field that was open, if any.
    """

    is_a_place: bool
    """
    Whether the goal says where the thing goes, and not which other thing is used.
    """

    exactness: float
    """
    How exact the action has to be, in m.

    Whatever moved further has moved.
    """

    happens: frozenset[Happening] | None = None
    """
    What happens to the thing in the action. None if nobody has said it.
    """

    others: Sequence[HasRootBody] = ()
    """
    What stands around, and should stay where it is.
    """

    measure_force: Callable[[], float | None] | None = None
    """
    The largest force on the thing, in N, if a source can measure that.

    This is where a physics simulation or a robot comes in.
    """

    bearable_force: float | None = None
    """
    How much the thing bears, in N.
    """

    before: Snapshot = field(init=False)
    """
    Where everything was, and how full.
    """

    part: HasMovableJoint | None = field(init=False)
    """
    The door, drawer or whatever else moves and is moved by the thing, such as by its
    handle. None if there is none.
    """

    opening_before: float | None = field(init=False)
    """
    How far that stood open, from 0 to 1.
    """

    def __post_init__(self) -> None:
        """
        Looks at the world before the action begins.
        """
        self.before = self.world.prepare()
        self.part = self._part_that_it_moves()
        self.opening_before = None if self.part is None else self._opening()

    def _part_that_it_moves(self) -> HasMovableJoint | None:
        """
        :return: The closest thing that the thing is attached to, or is itself, and that
            moves on a joint. None if it is taken away from where it is.
        """
        if self.happens is None or not self._stays_attached:
            return None
        parts = {
            each.root: each
            for each in self.world.world.get_semantic_annotations_by_type(
                semantic_annotation_type=HasMovableJoint
            )
            if each.movable_joint is not None
        }
        body = self.thing.root
        while body not in parts and body.parent_connection is not None:
            body = body.parent_connection.parent
        return parts.get(body)

    @property
    def _stays_attached(self) -> bool:
        """
        Whether the hand moves the thing where it is attached, and does not lift it.
        """
        return (
            Happening.TAKEN in self.happens and Happening.LIFTED not in self.happens
        )

    def _opening(self) -> float:
        """
        :return: How far the part stands open.
        """
        return self._ask(question=OpeningOf(part=self.part))

    def _ask(self, *, question: Any) -> Any:
        """
        :return: What the world agent answers.
        """
        return self.world.ask(question, asked_by="coordinator").holds

    @property
    def name(self) -> str:
        """
        The name of the thing.
        """
        return self.thing.root.name.name

    # %% what can be looked up

    def measures(self) -> list[Measure]:
        """
        :return: Everything that can be looked up after the action.
        """
        found = [self._stands_on_goal()] if self.is_a_place else []
        found += self._always()
        if self.part is not None:
            found += self._about_the_opening()
        if self.thing.root in self.before.levels:
            found += self._about_the_contents()
        return found

    def _stands_on_goal(self) -> Measure:
        """
        :return: Whether the thing is where it was to go.
        """
        return Measure(
            name=f"{self.name} stands on what was chosen for {self.goal}",
            kind=Observable.PLACE,
            look=self.look_what_it_stands_on,
            what=Result(first="object", relation="stands on", second=self.goal),
        )

    def _always(self) -> list[Measure]:
        """
        :return: What can be looked up after every action.
        """
        name = self.name
        measures = [
            Measure(
                name=f"{name} is held by the robot",
                kind=Observable.PLACE,
                look=self.look_who_holds_it,
                what=Result(first="object", relation="is held by", second="hand"),
                wanted=self._is_held_in_the_end(),
            ),
            Measure(
                name=f"{name} is upright",
                kind=Observable.POSTURE,
                look=self.look_how_it_is_tilted,
                what=Result(first="object", relation="is upright"),
            ),
            Measure(
                name=f"{name} is higher than before",
                kind=Observable.PLACE,
                look=self.look_how_high_it_is,
                what=Result(first="object", relation="is higher than before"),
                wanted=self._is_lifted_in_the_end(),
            ),
            Measure(
                name="something else has been moved",
                kind=Observable.PLACE,
                look=self.look_what_else_moved,
                what=Result(first="something around", relation="has moved"),
            ),
            Measure(
                name=f"something pressed on {name} harder than it bears",
                kind=Observable.FORCE,
                look=self.look_how_hard_it_was_pressed,
                what=Result(first="object", relation="is pressed harder than it bears"),
            ),
        ]
        if self.happens is None or not self._stays_attached:
            return measures
        # a handle goes where its door goes, so its height says nothing
        return [each for each in measures if each.look != self.look_how_high_it_is]

    def _is_held_in_the_end(self) -> bool | None:
        """
        :return: Whether what happens to the thing leaves it in the hand. None if
            nothing says so.
        """
        if self.happens is None:
            return None
        if Happening.LET_GO in self.happens:
            return False
        return True if Happening.TAKEN in self.happens else None

    def _is_lifted_in_the_end(self) -> bool | None:
        """
        :return: That it is, if it is lifted and not set down again. None otherwise,
            since what is set down can end up higher or lower.
        """
        if self.happens is None or Happening.SET_DOWN in self.happens:
            return None
        return True if Happening.LIFTED in self.happens else None

    def _about_the_opening(self) -> list[Measure]:
        """
        :return: What can be looked up if the thing moves a door, a drawer or the like.
        """
        name = self.part.root.name.name
        return [
            Measure(
                name=f"{name} stands further open than before",
                kind=Observable.PLACE,
                look=self.look_whether_it_is_further_open,
                what=Result(first="what it moves", relation="is further open"),
            ),
            Measure(
                name=f"{name} is further shut than before",
                kind=Observable.PLACE,
                look=self.look_whether_it_is_further_shut,
                what=Result(first="what it moves", relation="is further shut"),
            ),
        ]

    def _about_the_contents(self) -> list[Measure]:
        """
        :return: What can be looked up if the thing has something in it.
        """
        name, goal = self.name, self.goal
        found = [
            Measure(
                name=f"as much is in {name} as before",
                kind=Observable.LIQUID,
                look=self.look_what_is_left,
                what=Result(
                    first="contents",
                    relation="are as much as before in",
                    second="object",
                ),
            )
        ]
        if goal is None or self.is_a_place:
            return found
        arrived = Measure(
            name=f"there is more in what was chosen for {goal} than before",
            kind=Observable.LIQUID,
            look=self.look_what_arrived,
            what=Result(
                first="contents", relation="are more than before in", second=goal
            ),
        )
        nothing_lost = Measure(
            name=f"everything that left {name} is in what was chosen for {goal}",
            kind=Observable.LIQUID,
            look=self.look_what_ran_over,
            what=Result(
                first="contents",
                relation="have all come from the object into",
                second=goal,
            ),
        )
        return [*found, arrived, nothing_lost]

    # %% looking, once the action is over. A measure calls these with the step alone.

    @called_positionally
    def look_what_it_stands_on(self, step: Step) -> Observation:
        """
        :return: Whether the thing stands on what was chosen.
        """
        chosen = self._chosen(step=step)
        if chosen is None:
            return Observation(holds=False, words="nothing was chosen")
        stands = self._ask(question=StandsOn(thing=self.thing, furniture=chosen.thing))
        verb = "stands" if stands else "does not stand"
        return Observation(holds=stands, words=f"{self.name} {verb} on {chosen.name}")

    @called_positionally
    def look_who_holds_it(self, step: Step) -> Observation:
        """
        :return: Whether the thing is in a hand.
        """
        arm = hand_that_holds(thing=self.thing, world=self.world)
        by = "nobody" if arm is None else arm.end_effector.tool_frame.name.name
        return Observation(holds=arm is not None, words=f"{self.name} is held by {by}")

    @called_positionally
    def look_how_it_is_tilted(self, step: Step) -> Observation:
        """
        :return: Whether the thing is upright.
        """
        slope = self._ask(question=TiltOf(thing=self.thing))
        return Observation(
            holds=self._ask(question=IsUpright(thing=self.thing)),
            words=f"{self.name} is tilted by {np.degrees(slope):.0f} degrees",
        )

    @called_positionally
    def look_how_high_it_is(self, step: Step) -> Observation:
        """
        :return: Whether the thing is higher than before.
        """
        higher = self._ask(question=RiseSince(thing=self.thing, before=self.before))
        comparison = "higher" if higher > 0 else "lower"
        return Observation(
            holds=higher > self.exactness,
            words=f"{self.name} is {abs(higher) * 100:.0f} cm {comparison} than before",
        )

    @called_positionally
    def look_whether_it_is_further_open(self, step: Step) -> Observation:
        """
        :return: Whether what the thing moves stands further open than before.
        """
        return self._opening_changed(is_wanted=lambda change: change > 0.01)

    @called_positionally
    def look_whether_it_is_further_shut(self, step: Step) -> Observation:
        """
        :return: Whether what the thing moves is further shut than before.
        """
        return self._opening_changed(is_wanted=lambda change: change < -0.01)

    def _opening_changed(self, *, is_wanted: Callable[[float], bool]) -> Observation:
        """
        :param is_wanted: Tells by the change of the opening whether it is so.
        :return: Whether it is so, with how far it stood open and stands open now.
        """
        now, before = self._opening(), self.opening_before
        return Observation(
            holds=is_wanted(now - before),
            words=f"{self.part.root.name.name} is {now:.0%} open, and was {before:.0%} "
            f"open",
        )

    @called_positionally
    def look_what_else_moved(self, step: Step) -> Observation:
        """
        :return: Whether something moved that should have stayed.
        """
        other = variable(HasRootBody, domain=self.others)
        has_moved = HasMovedSince(
            thing=other, before=self.before, further_than=self.exactness
        )
        found = self._ask(question=entity(other).where(has_moved))
        moved = [each.root.name.name for each in found]
        words = f"{', '.join(moved)} moved" if moved else "nothing else moved"
        return Observation(holds=bool(moved), words=words)

    @called_positionally
    def look_what_is_left(self, step: Step) -> Observation:
        """
        :return: Whether the thing is as full as before.
        """
        gain = self._gain(thing=self.thing)
        before = self.before.levels[self.thing.root]
        return Observation(
            holds=gain >= -0.01,
            words=f"{self.name} is {before + gain:.0%} full, and was {before:.0%} full",
        )

    @called_positionally
    def look_what_arrived(self, step: Step) -> Observation:
        """
        :return: Whether what was chosen is fuller than before.
        """
        chosen = self._chosen(step=step)
        gain = NOT_KNOWN if chosen is None else self._gain(thing=chosen.thing)
        if gain is NOT_KNOWN:
            return self._not_measurable()
        before = self.before.levels[chosen.thing.root]
        return Observation(
            holds=gain > 0.01,
            words=f"{chosen.name} is {before + gain:.0%} full, and was {before:.0%} full",
        )

    @called_positionally
    def look_what_ran_over(self, step: Step) -> Observation:
        """
        :return: Whether everything that left the thing is in what was chosen.
        """
        chosen = self._chosen(step=step)
        gain = NOT_KNOWN if chosen is None else self._gain(thing=chosen.thing)
        if gain is NOT_KNOWN:
            return self._not_measurable()
        left = -self._gain(thing=self.thing) * self.thing.capacity
        arrived = gain * chosen.thing.capacity
        return Observation(
            holds=left - arrived <= 2e-6,
            words=f"{left * 1e6:.0f} ml left {self.name}, "
            f"and {arrived * 1e6:.0f} ml came into {chosen.name}",
        )

    def _gain(self, *, thing: HasRootBody) -> float | NotKnown:
        """
        :return: By how much a thing is fuller than before, if that is measured.
        """
        return self._ask(question=FillLevelGainSince(thing=thing, before=self.before))

    @called_positionally
    def look_how_hard_it_was_pressed(self, step: Step) -> Observation:
        """
        :return: Whether the thing was pressed harder than it bears.
        """
        force = None if self.measure_force is None else self.measure_force()
        bearable = self.bearable_force
        if force is None or bearable is None:
            return Observation(holds=NOT_KNOWN, words="nobody measured a force")
        return Observation(
            holds=force > bearable,
            words=f"at most {force:.1f} N pressed on {self.name}, "
            f"which bears {bearable:.1f} N",
        )

    def _chosen(self, *, step: Step) -> Option | None:
        """
        :return: What was chosen for the goal in the end.
        """
        return step.decisions[self.goal].chosen

    @staticmethod
    def _not_measurable() -> Observation:
        """
        :return: That it cannot be told how full something is.
        """
        return Observation(holds=NOT_KNOWN, words="nobody can measure it")
