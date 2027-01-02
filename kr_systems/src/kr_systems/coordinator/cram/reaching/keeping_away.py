"""
Has Giskard keep the hand and what it holds away from others.

In here is only from what, and how far, as far as there is room. Where the goals are,
and whether they can be reached like that, is up to Coraplex and Giskard, which try it.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.careful_execution.care_settings import (
    HAND_AWAY,
    Applied,
    KeepAwayFromOthers,
    in_the_hand,
)
from kr_systems.cram_interface.actions import Action
from kr_systems.cram_interface.things import HasRootBody, HasSupportingSurface
from kr_systems.cram_interface.world import Body
from kr_systems import Happening
from kr_systems.coordinator.cram.reaching.reach_before_trying import (
    links_behind_the_hand,
)
from krrood.entity_query_language.factories import entity, variable
from krrood.entity_query_language.predicate import symbolic_function
from kr_systems.careful_execution.what_happens import BOOK


@symbolic_function
def carries_things(body: Body) -> bool:
    """
    :return: Whether other things are put on or into it, as the digital twin sees it.
    """
    surface = variable(HasSupportingSurface, domain=body._world.semantic_annotations)
    return bool(entity(surface).where(surface.root == body).tolist())


@dataclass(kw_only=True)
class KeepAsFarAsTheGoalLeaves(KeepAwayFromOthers):
    """
    Asks for a distance, or for as much of it as is left once something is at its goal.
    """

    just_not_touching: float = 0.002
    """
    What is asked for at least, in m.
    """

    to_spare: float = 0.005
    """
    How much less is asked for than the goal leaves, in m, since no goal is reached
    exactly.
    """

    def _kept(
        self,
        *,
        action: Action,
        thing: Body,
        moved: list[Body],
        others: list[Body],
        asked: float,
    ) -> dict[Body, float]:
        """
        :param thing: What is taken or put somewhere.
        :param moved: What is to stay away: a part of the robot or what it holds.
        :param asked: How far it is to stay away if there is room for that, in m.
        :return: How far it is to stay away from each of the others, in m.
        """
        near = self._at_the_goals(action, thing, moved, others)
        left = {other: room - self.to_spare for other, room, _ in near}
        return {
            other: max(min(asked, left.get(other, asked)), self.just_not_touching)
            for other in others
        }


@dataclass(kw_only=True)
class KeepApart(KeepAsFarAsTheGoalLeaves):
    """
    Asks for the whole distance, or for as much of it as the goal leaves: beside a glass
    on a set table there is less room for the knife.

    Nothing is asked for of what the thing is put on, and of a vessel that something
    gets into only that it is not touched. What is pressed or rubbed on purpose is left
    out.
    """

    def apply(self, *, plan_node: Action) -> None:
        """
        Adds the rules for Giskard to the action.
        """
        self.leeway.changed.append(plan_node)
        thing = self._thing(plan_node)
        applied = Applied(
            type(plan_node).__name__, str(thing.name.name), ["gently (fragile)"]
        )
        is_taken = thing in BOOK.things(plan_node, Happening.TAKEN)
        held = [] if is_taken else [thing.root]
        hand = [
            each
            for each in plan_node.arm.end_effector.bodies_with_collision
            if each is not thing.root
        ]
        for others, distance in self._others(action=plan_node, held=thing.root):
            if not others:
                continue
            for moved, asked in ((hand, min(distance, HAND_AWAY)), (held, distance)):
                if not moved:
                    continue
                kept = self._kept(
                    action=plan_node,
                    thing=thing.root,
                    moved=moved,
                    others=others,
                    asked=asked,
                )
                for other, distance_kept in kept.items():
                    self._keep_apart(plan_node, moved, [other], distance_kept)
                    applied.settings[f"away from {other.name.name}"] = distance_kept
        if applied.settings:
            self.report.append(applied)

    @staticmethod
    def _bodies(*, action: Action, happenings: tuple[Happening, ...]) -> list[Body]:
        """
        :return: The bodies of what one of these happens to in an action.
        """
        things = BOOK.things(action, *happenings)
        return [each.root if isinstance(each, HasRootBody) else each for each in things]

    def _others(self, *, action: Action, held: Body) -> list[tuple[list[Body], float]]:
        """
        :param held: What is held, or is about to be.
        :return: What is to be kept away from, with how far.
        """
        vessel = self._bodies(action=action, happenings=(Happening.FILLED,))
        touched = self._bodies(
            action=action, happenings=(Happening.PRESSED, Happening.RUBBED)
        )
        left_out = {held, *vessel, *touched, *action.robot.bodies}
        body = variable(Body, domain=action.world.bodies_with_collision)
        surfaces = {*entity(body).where(carries_things(body)).tolist()}
        around = [
            each
            for each in action.world.bodies_with_collision
            if each not in left_out and each not in surfaces
        ]
        fragile = [each for each in around if self._is_fragile(each)]
        loose = [
            each for each in around if each not in fragile and self._is_loose(each)
        ]
        found = [(vessel, self.just_not_touching), (fragile, self.leeway["distance"])]
        if self.leeway.keeps("knock"):
            found.append((loose, self.leeway["loose"]))
        return found


@dataclass(kw_only=True)
class LetTheArmDown(KeepAsFarAsTheGoalLeaves):
    """
    Lets the arm behind the hand get closer to the table in putting something down.

    By itself, Giskard keeps the forearm 5 cm away from everything. A forearm that is
    low over a table then stops before what the hand holds stands on it. That is so for
    whatever is put down, whether or not somebody advises care.

    Where a wrist is then is given by where the hand goes, so it is asked for no more
    than that leaves.
    """

    arm_away: float = 0.02
    """
    How far the arm still stays away from everything, in m.
    """

    def is_applicable(self, *, plan_node: Action) -> bool:
        """
        :return: Whether something is put down.
        """
        found = in_the_hand(plan_node)
        return found is not None and Happening.SET_DOWN in found[1]

    def apply(self, *, plan_node: Action) -> None:
        """
        Adds the rule for Giskard to the action.
        """
        held = self._thing(plan_node).root
        own = {held, *plan_node.robot.bodies}
        around = [x for x in plan_node.world.bodies_with_collision if x not in own]
        hand = {held, *plan_node.arm.end_effector.bodies_with_collision}
        behind = [x for x in plan_node.arm.bodies_with_collision if x not in hand]
        self._keep_apart(plan_node, behind, around, self.arm_away)
        wrist = self._fixed_to_the_hand(action=plan_node)
        kept = self._kept(
            action=plan_node,
            thing=held,
            moved=wrist,
            others=around,
            asked=self.arm_away,
        )
        for other, distance in kept.items():
            if distance < self.arm_away:
                self._keep_apart(plan_node, wrist, [other], distance)

    @staticmethod
    def _fixed_to_the_hand(*, action: Action) -> list[Body]:
        """
        :return: The links that always move together with the hand.
        """
        return links_behind_the_hand(arm=action.arm, robot=action.robot)
