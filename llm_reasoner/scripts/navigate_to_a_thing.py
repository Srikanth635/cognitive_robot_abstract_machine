"""
Drive the PR2 in the apartment to where an arm reaches a thing named by its handle, with
``--pick-up`` pick it up there, and with ``--place-on`` put it down on a surface: each
stage's candidates from coraplex that pass a kinematic trial are tried in Isaac until
one works. ``--kinematic-only`` starts no Isaac.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import islice
from pathlib import Path

from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.navigation import PathPlanningNavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
)
from cramph.context import StatechartContext
from krrood.entity_query_language.backends import EntityQueryLanguageGenerativeBackend
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasSupportingSurface,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from typing_extensions import Iterator
from semantic_digital_twin.world_description.graph_of_convex_sets.boxes import (
    PlanarGraphOfBoundingBoxes,
)

from llm_reasoner.belief_state.kinematic_trials import KinematicTrials
from llm_reasoner.belief_state.standing_poses import StandingPoses
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.hypothetical_world_process import IsaacInterpreter
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.trials import (
    ProcessTrialRunner,
    Trial,
    TriedAction,
    TrialRequest,
)
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithTableware


# %% what is found
@dataclass(frozen=True, kw_only=True)
class Stance:
    """
    Where coraplex proposes the robot stands, and what it then does there.
    """

    before: list[Action]
    """
    What the robot does before it drives there; nothing for the first stage.
    """

    pose: Pose2D
    """
    Where the base is to stand, in the frame of the world.
    """

    then: list[Action]
    """
    What the robot does once it stands there; nothing for a bare drive.
    """


class KinematicOutcome(StrEnum):
    """
    How a sampled standing pose fared before Isaac.
    """

    PASSED = "passed"
    """
    Parking the arms and driving there along a planned path ran to its end on a copy
    of the world.
    """

    GOAL_NOT_FREE = "goal_not_free"
    """
    The pose lies where the floor's free space for the base is occupied, so no path
    leads there and it was not tried.
    """

    TRIAL_FAILED = "trial_failed"
    """
    The kinematic trial failed, a collision for example.
    """


@dataclass(frozen=True, kw_only=True)
class KinematicCandidate:
    """
    A standing pose sampled by coraplex, with how its kinematic trial went.
    """

    sample_number: int
    """
    Where the stance stands among those coraplex proposed, counted from one.
    """

    stance: Stance
    """
    Where the robot stands and what it then does.
    """

    outcome: KinematicOutcome
    """
    How the pose fared.
    """

    seconds: float
    """
    How long the kinematic trial took.
    """


@dataclass(frozen=True, kw_only=True)
class IsaacAttempt:
    """
    How driving to one standing pose went under physics in Isaac.
    """

    candidate: KinematicCandidate
    """
    The standing pose driven to.
    """

    trial: Trial
    """
    The trial the drive ran in.
    """

    other_things_moved: dict[str, float]
    """
    How far, in metres, each thing lying free moved further than the limit, by name.
    """

    seconds: float
    """
    How long the trial took, waiting for Isaac included.
    """

    @property
    def worked(self) -> bool:
        """
        Whether the drive ran through and moved nothing else.
        """
        return self.trial.ran_through and not self.other_things_moved


# %% the navigation
@dataclass(kw_only=True)
class NavigationToAThing:
    """
    Finds where the robot stands to reach a thing with an arm: coraplex's samples kept
    where a kinematic trial passes, then tried in Isaac until one works.
    """

    belief_state: BeliefState
    """
    The world as the robot believes it.
    """

    robot: PR2
    """
    The robot that drives.
    """

    thing: HasRootBody
    """
    What the arm is to reach.
    """

    arm: Arm
    """
    The arm that is to reach it.
    """

    candidates_wanted: int = 5
    """
    How many standing poses that pass the kinematic trial are tried in Isaac at most.
    """

    picks_up: bool = False
    """
    Whether the robot picks :attr:`thing` up once it stands there, by coraplex's
    :class:`MoveAndPickUpAction`, instead of only driving there.
    """

    surface: HasSupportingSurface | None = None
    """
    What :attr:`thing` is put down on once picked up; none to only pick it up.
    """

    place_goals_sampled: int = 10
    """
    How many places on :attr:`surface` are sampled to put :attr:`thing` down at.
    """

    stances_per_place_goal: int = 4
    """
    How many standing poses are looked at around each place on :attr:`surface`.
    """

    stances_looked_at: int = 40
    """
    How many of coraplex's stances are looked at at most to find those wanted.
    """

    moved_limit: float = 0.005
    """
    How far, in metres, a thing lying free may move during a drive without the drive
    counting as having pushed it.
    """

    kinematic_candidates: list[KinematicCandidate] = field(
        default_factory=list, init=False
    )
    """
    Every sampled pose looked at, in the order sampled.
    """

    free_space: PlanarGraphOfBoundingBoxes | None = field(default=None, init=False)
    """
    Where the base can stand on the floor, as path planning sees it.
    """

    place_goals: list[Pose] = field(default_factory=list, init=False)
    """
    Where on :attr:`surface` the thing may be put down, standing as it stands now, in
    the frame of the world.
    """

    def prepare_the_floor(self) -> None:
        """
        Find the free space of the floor the robot stands on now; planning a path
        otherwise adds the floor's surface to the world the first time, and Isaac
        refuses a world whose structure changes while it simulates.
        """
        (floor,) = self.belief_state.world.get_semantic_annotations_by_type(Floor)
        self.free_space = floor.navigable_space(robot=self.robot, margin=0.0)

    def prepare_the_surface(self) -> None:
        """
        Sample the places on :attr:`surface` by SDT, turned as :attr:`thing` stands now;
        sampling adds the surface's top to the world the first time, which Isaac
        refuses while it simulates.
        """
        world = self.belief_state.world
        orientation = self.thing.root.global_pose.orientation.to_np()
        for point in self.surface.sample_points_from_surface(
            body_to_sample_for=self.thing, amount=self.place_goals_sampled
        ):
            position = world.transform(point, world.root).to_np()[:3]
            self.place_goals.append(
                Pose.from_xyz_quaternion(
                    *position, *orientation, reference_frame=world.root
                )
            )

    def goal_is_free(self, *, pose: Pose2D) -> bool:
        """
        :return: Whether the base may stand at the pose as path planning sees it.
        """
        space = self.free_space
        return space.is_free(
            point=space.world.transform(
                pose.position, space.search_space.reference_frame
            )
        )

    def kinematic_outcome(
        self, *, trials: KinematicTrials, stance: Stance
    ) -> KinematicOutcome:
        """
        :return: How the stance fares: not tried where its pose is not free, otherwise
            as its kinematic trial went.
        """
        if not self.goal_is_free(pose=stance.pose):
            return KinematicOutcome.GOAL_NOT_FREE
        if trials.succeeds(robot=self.robot, actions=self.actions(stance=stance)):
            return KinematicOutcome.PASSED
        return KinematicOutcome.TRIAL_FAILED

    def actions(self, *, stance: Stance) -> list[Action]:
        """
        :return: What comes before the stance, parking the arms or, when the stance
            puts the thing down, raising the torso with the thing still held out,
            driving to the stance's pose along a planned path, then what the stance does
            there.
        """
        carried = [
            self.thing
            for action in stance.then
            if isinstance(action, MoveAndPlaceAction)
        ]
        return [
            *stance.before,
            MoveTorsoAction(torso_state=TorsoState.HIGH)
            if carried
            else ParkArmsAction(arms=self.robot.all_arms),
            PathPlanningNavigateAction(
                planar_goal_pose=stance.pose, carried_objects=carried
            ),
            *stance.then,
        ]

    def stances(self) -> Iterator[Stance]:
        """
        :return: coraplex's stances in the order it proposes them: the standing poses
            sampled at the arm's reach, or, when picking up, its pick-ups from them by
            the grasps closest to each.
        """
        world = self.belief_state.world
        context = StatechartContext.with_extensions(
            world=world,
            extensions=[
                RobotAccess(robot=self.robot),
                StatementGrounding(sampling_seed=0),
            ],
        )
        if not self.picks_up:
            sampled = StandingPoses(
                world=world,
                grasps=self.belief_state.grasps,
                trials=KinematicTrials(world=world),
            ).sampled(
                target_pose=Pose(reference_frame=self.thing.root),
                arm=self.arm,
                pose_count=self.stances_looked_at,
            )
            return (Stance(before=[], pose=pose, then=[]) for pose in sampled)
        pick_ups = EntityQueryLanguageGenerativeBackend().evaluate(
            expression=MoveAndPickUpAction.from_graspable_by_closest_grasps(
                graspable=self.thing, arm=self.arm, context=context
            )
        )
        return (
            Stance(before=[], pose=pick_up.navigate.planar_goal_pose, then=[pick_up])
            for pick_up in islice(pick_ups, self.stances_looked_at)
        )

    def placing_stances(self, *, pick_up: Stance) -> Iterator[Stance]:
        """
        :param pick_up: The stance that picks :attr:`thing` up first.
        :return: coraplex's places at each of :attr:`place_goals` in turn, standing
            where its reachability sampling puts the robot around the goal.
        """
        world = self.belief_state.world
        standing_poses = StandingPoses(
            world=world,
            grasps=self.belief_state.grasps,
            trials=KinematicTrials(world=world),
        )
        return (
            Stance(
                before=self.actions(stance=pick_up),
                pose=pose,
                then=[
                    MoveAndPlaceAction.from_standing_position(
                        standing_position=pose,
                        graspable=self.thing,
                        goal_pose=goal,
                        arm=self.arm,
                    )
                ],
            )
            for goal in self.place_goals
            for pose in standing_poses.sampled(
                target_pose=goal, arm=self.arm, pose_count=self.stances_per_place_goal
            )
        )

    def find_kinematic_candidates(
        self, *, stances: Iterator[Stance]
    ) -> list[KinematicCandidate]:
        """
        :return: The first :attr:`candidates_wanted` of the stances whose kinematic
            trial passed, looking at :attr:`stances_looked_at` at most; every stance
            looked at is kept in :attr:`kinematic_candidates`.
        """
        trials = KinematicTrials(world=self.belief_state.world)
        passed = []
        for number, stance in enumerate(
            islice(stances, self.stances_looked_at), start=1
        ):
            started = time.time()
            candidate = KinematicCandidate(
                sample_number=number,
                stance=stance,
                outcome=self.kinematic_outcome(trials=trials, stance=stance),
                seconds=time.time() - started,
            )
            self.kinematic_candidates.append(candidate)
            print(f"kinematic {self.line(candidate=candidate)}", flush=True)
            if candidate.outcome == KinematicOutcome.PASSED:
                passed.append(candidate)
            if len(passed) == self.candidates_wanted:
                break
        return passed

    def first_working_in_isaac(
        self, *, candidates: list[KinematicCandidate], runner: ProcessTrialRunner
    ) -> list[IsaacAttempt]:
        """
        :return: The attempts made, one per candidate in turn, the last the first that
            worked if any did.
        """
        attempts = []
        handles = self.belief_state.handles
        world = self.belief_state.world
        for candidate in candidates:
            started = time.time()
            (trial,) = runner.run_trials(
                requests=[
                    TrialRequest(
                        tried_actions=[
                            TriedAction(action=action, stated_fields={})
                            for action in self.actions(stance=candidate.stance)
                        ],
                        filling=None,
                    )
                ]
            )
            attempt = IsaacAttempt(
                candidate=candidate,
                trial=trial,
                other_things_moved={
                    handles.handle_of(
                        individual=world.get_kinematic_structure_entity_by_id(
                            move.body_id
                        )
                    ): round(move.distance_moved, 3)
                    for move in trial.free_object_moves
                    if move.distance_moved > self.moved_limit
                    and move.body_id != self.thing.root.id
                },
                seconds=time.time() - started,
            )
            attempts.append(attempt)
            print(f"isaac {self.isaac_line(attempt=attempt)}", flush=True)
            if attempt.worked:
                break
        return attempts

    @staticmethod
    def line(*, candidate: KinematicCandidate) -> str:
        """
        :return: The candidate in one line.
        """
        pose = candidate.stance.pose
        grasps = [
            action.pick_up.grasp_candidate.grasp_pose
            for action in candidate.stance.then
            if isinstance(action, MoveAndPickUpAction)
        ]
        grasp = "".join(
            " approach along ({:.2f}, {:.2f}, {:.2f})".format(*each.to_np()[:3, 0])
            for each in grasps
        ) + "".join(
            " place at ({:.2f}, {:.2f}, {:.2f})".format(
                *action.place.goal_pose.to_np()[:3, 3]
            )
            for action in candidate.stance.then
            if isinstance(action, MoveAndPlaceAction)
        )
        return (
            f"#{candidate.sample_number} x={float(pose.x):.2f} y={float(pose.y):.2f} "
            f"yaw={float(pose.yaw):.2f}{grasp} {candidate.outcome} "
            f"{candidate.seconds:.1f} s"
        )

    def isaac_line(self, *, attempt: IsaacAttempt) -> str:
        """
        :return: The attempt in one line, with the failure of the action that failed.
        """
        failures = [
            f"{report.failure.failure_type.__name__}: "
            f"{report.failure.failure_message[:200]}"
            for report in attempt.trial.reports
            if report.failure is not None
        ]
        return (
            f"{self.line(candidate=attempt.candidate)} | worked={attempt.worked} "
            f"ran_through={attempt.trial.ran_through} "
            f"moved={attempt.other_things_moved} {attempt.seconds:.1f} s "
            f"{' '.join(failures)}"
        )


# %% running it
def navigation_in_the_apartment(
    *,
    thing_handle: str,
    arm_handle: str,
    candidates_wanted: int,
    picks_up: bool,
    surface_handle: str | None,
) -> NavigationToAThing:
    """
    :return: The navigation of the PR2 in the apartment with tableware to where the arm
        of the handle reaches the thing of the handle, the floor and the surface of the
        handle, if any, prepared.
    """
    belief_state = BeliefState(world=Pr2InApartmentWithTableware().create_world())
    world = belief_state.world
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    by_handle = {
        belief_state.handles.handle_of(individual=individual): individual
        for individual in [
            *world.get_semantic_annotations_by_type(HasRootBody),
            *robot.all_arms,
        ]
    }
    navigation = NavigationToAThing(
        belief_state=belief_state,
        robot=robot,
        thing=by_handle[thing_handle],
        arm=by_handle[arm_handle],
        candidates_wanted=candidates_wanted,
        picks_up=picks_up or surface_handle is not None,
        surface=None if surface_handle is None else by_handle[surface_handle],
    )
    navigation.prepare_the_floor()
    if navigation.surface is not None:
        navigation.prepare_the_surface()
    return navigation


def navigate(
    *,
    thing_handle: str,
    arm_handle: str,
    candidates_wanted: int,
    picks_up: bool,
    surface_handle: str | None,
    kinematic_only: bool,
) -> None:
    """
    Find the kinematic candidates for reaching the thing with the arm and, unless
    kinematic only, try them in Isaac until one works; with a surface, only the
    kinematic candidates for putting it down there after the first pick-up passed.
    """
    navigation = navigation_in_the_apartment(
        thing_handle=thing_handle,
        arm_handle=arm_handle,
        candidates_wanted=candidates_wanted,
        picks_up=picks_up,
        surface_handle=surface_handle,
    )
    world = navigation.belief_state.world
    robot = navigation.robot
    started = time.time()
    candidates = navigation.find_kinematic_candidates(stances=navigation.stances())
    print(
        f"kinematic: {len(candidates)} passed of "
        f"{len(navigation.kinematic_candidates)} tried in {time.time() - started:.0f} s",
        flush=True,
    )
    if navigation.surface is not None and candidates:
        started = time.time()
        places = navigation.find_kinematic_candidates(
            stances=navigation.placing_stances(pick_up=candidates[0].stance)
        )
        print(
            f"kinematic places: {len(places)} passed in {time.time() - started:.0f} s",
            flush=True,
        )
        return
    if kinematic_only or not candidates:
        return
    mirror = IsaacMirror(
        believed_world=world,
        scene_directory=Path(tempfile.mkdtemp(prefix="navigate_mirror_")),
    )
    started = time.time()
    runner = ProcessTrialRunner.launch(
        interpreter=IsaacInterpreter.from_environment(), mirror=mirror, robot=robot
    )
    print(f"isaac ready in {time.time() - started:.0f} s", flush=True)
    try:
        attempts = navigation.first_working_in_isaac(
            candidates=candidates, runner=runner
        )
    finally:
        runner.stop()
        mirror.stop()
    chosen = [attempt for attempt in attempts if attempt.worked]
    print(
        "chosen: "
        + (navigation.line(candidate=chosen[0].candidate) if chosen else "none")
        + f" after {len(attempts)} of {len(candidates)} tried in Isaac",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thing", default="Plate#1")
    parser.add_argument("--arm", default="PR2LeftArm#1")
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--pick-up", action="store_true")
    parser.add_argument("--place-on", default=None)
    parser.add_argument("--kinematic-only", action="store_true")
    arguments = parser.parse_args()
    navigate(
        thing_handle=arguments.thing,
        arm_handle=arguments.arm,
        candidates_wanted=arguments.candidates,
        picks_up=arguments.pick_up,
        surface_handle=arguments.place_on,
        kinematic_only=arguments.kinematic_only,
    )
