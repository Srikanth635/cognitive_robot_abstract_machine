"""
Runs one start of one task, either with our systems or with CRAM alone::

    python run.py tasks.json 3 0 ours results
    python run.py tasks.json 3 0 cram results

Our systems get the goal and nothing else. CRAM alone has no planner for goals, so it
gets a plan written by hand in the right order, with its own ways of finding positions,
and tries one arm after the other. Without an action of CRAM no plan can be written.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
from judge import Judge
from stock import EVERYTHING, Room

sys.path.insert(0, str(Path(__file__).parents[1]))
warnings.filterwarnings("ignore")

from semantic_digital_twin.datastructures.definitions import TorsoState  # noqa: E402
from krrood.entity_query_language.factories import and_, literal, not_  # noqa: E402
from krrood_spatial_math.spatial_types import Pose3Dimensional  # noqa: E402
from kr_systems.knowledge_systems.frames.digital_twin import Frames  # noqa: E402
from semantic_digital_twin.reasoning.predicates import SupportedBy  # noqa: E402
from set_table_with_pr2 import (  # noqa: E402
    Physics,
    backend_carrier,
    describe_errand,
    describe_handling,
)
from watching import Watcher  # noqa: E402
from kr_systems.world.world_agent import IsOpen, OpeningOf  # noqa: E402

from kr_systems.planner.execution.carrying_out import Reacher  # noqa: E402
from kr_systems.planner.goals.needs import IsNoted  # noqa: E402


MINUTES = 25
"""
How long one side may take for one start. After that it is judged as it stands.
"""


CANDIDATES = 500
"""
How many ways CRAM alone may try for one step, which is as many as our systems may.
"""

SHUT = 0.1
"""
How far open something may be at most to count as shut, as a part of the whole way.
Coraplex itself stops a few percent before the end.
"""


class TimeIsUp(BaseException):
    """
    Is no failure of a step, so that nobody takes it for one and goes on.
    """


def stop(*_) -> None:
    raise TimeIsUp()


def built(*, task: dict, start: dict) -> tuple[Room, dict]:
    """
    :return: The kitchen with everything in it.
    """
    room = Room.of(kitchen=task["kitchen"], meshes=Path(tempfile.mkdtemp()))
    room.add_robot(name=task["robot"], **start["robot"])
    things = {each["name"]: room.add(**each) for each in start["things"]}
    return room, things


def goal_of(*, task: dict, start: dict, room: Room, things: dict):
    """
    :return: What is wanted, as a condition in EQL.
    """
    surface = room.surfaces()[task["surface"]]
    if task["kind"] in ("bring_out", "bring_over"):
        thing = literal(things[task["thing"]])
        return SupportedBy(supported=thing.root, supporting=literal(surface).root)
    if task["kind"] == "put_away":
        thing = literal(things[task["thing"]])
        carrier = room.world.get_body_by_name(name=start["target"])
        part = room.opening_furniture()[task["part"]]
        return and_(
            SupportedBy(supported=thing.root, supporting=literal(carrier)),
            not_(IsOpen(part=literal(part))),
        )
    if task.get("part"):
        about = room.opening_furniture()[task["part"]]
    else:
        about = things[task["thing"]] if task["thing"] else surface
    return IsNoted(thing=literal(about), name=task["state"])


# %% CRAM alone


def keep_few_failures(*, kept: int = 20) -> None:
    """
    CRAM keeps the whole plan of each candidate that failed, for its explanations. With
    hundreds of them that takes more memory than there is, so only the last ones stay.
    """
    from coraplex.plans.underspecified import ActionTrial

    usual = ActionTrial.succeeds

    def succeeds(self, **about) -> bool:
        worked = usual(self, **about)
        del self.failed_trials[:-kept]
        return worked

    ActionTrial.succeeds = succeeds


def written_by_hand(*, task: dict, start: dict, room: Room, things: dict, watchers):
    """
    Does one part after the other as CRAM's own examples do.

    :return: Whether CRAM says that all of it is done, and why not.
    """
    from coraplex.plans.context_extensions import RobotAccess
    from coraplex.robot_plans.actions.composite.tool_based import (
        CuttingAction,
        MixingAction,
        WipingAction,
    )
    from coraplex.robot_plans.actions.composite.transporting import (
        MoveAndOpenAction,
        MoveAndPickUpAction,
        TransportAction,
    )
    from coraplex.robot_plans.actions.core.container import CloseAction
    from coraplex.robot_plans.actions.core.robot_body import (
        MoveTorsoAction,
        ParkArmsAction,
    )
    from kr_systems.planner.execution import carrying_out as ours

    robot = room.robot
    said = []

    def executor():
        context = ours.StatechartContext.with_extensions(
            world=room.world,
            extensions=[
                RobotAccess(robot=robot),
                ours.StatementGrounding(candidates_to_try=CANDIDATES),
            ],
        )
        made = ours.KinematicallySimulatedPlanExecutor(
            context=context, collision_avoidance=True
        )
        made.extensions.extend(watchers)
        return made

    def done(write) -> bool:
        for arm in robot.all_arms:
            runs = executor()
            try:
                steps = write(arm, runs.context)
                plan = ours.Sequence(
                    nodes=[
                        ParkArmsAction(arms=robot.all_arms),
                        MoveTorsoAction(torso_state=TorsoState.HIGH),
                        *steps,
                    ]
                )
                chart = ours.Statechart(context=runs.context)
                chart.add_node(node=plan)
                runs.compile(statechart=chart)
                runs.execute()
                if plan.life_cycle_state.name == "SUCCEEDED":
                    return True
                said.append(plan.life_cycle_state.name)
            except Exception as problem:  # noqa: BLE001  whatever CRAM says
                said.append(f"{type(problem).__name__}: {str(problem)[:300]}")
        return False

    def opened(arm, context):
        return [
            MoveAndOpenAction.from_handle_by_closest_grasps(
                handle=part.handle, arm=arm, context=context
            ),
            ParkArmsAction(arms=robot.all_arms),
        ]

    def shut(arm, context):
        way = MoveAndOpenAction.from_handle_by_closest_grasps(
            handle=part.handle, arm=arm, context=context
        )
        return [closing(way=way, arm=arm, part=part, context=context)]

    def closing(*, way, arm, part, context):
        from coraplex.locations.locations import ReachabilityLocation
        from coraplex.querying.grasp_closeness import GraspsByCloseness
        from krrood.entity_query_language.factories import a, variable, variable_from
        from coraplex.robot_plans.actions.core.navigation import NavigateAction
        from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional

        handle = Pose3Dimensional(reference_frame=part.handle.root)
        standing = variable(
            Pose2Dimensional,
            domain=ReachabilityLocation(target_pose=handle, arm=arm, context=context),
        )
        return a(ours.Sequence)(
            nodes=[
                a(NavigateAction)(planar_goal_pose=standing),
                a(CloseAction)(
                    grasp_candidate=variable_from(
                        GraspsByCloseness(
                            graspable=part.handle, standing_position=standing
                        )
                    ),
                    arm=arm,
                ),
            ]
        )

    def brought(*, thing, carrier) -> bool:
        points = carrier.sample_points_from_surface(body_to_sample_for=thing, amount=20)
        for point in points[:3]:

            def write(arm, context, point=point):
                goal = Pose3Dimensional.from_xyz_rpy(
                    x=float(point.x),
                    y=float(point.y),
                    z=float(point.z),
                    reference_frame=point.reference_frame,
                )
                return [
                    TransportAction.from_graspable_by_closest_grasps(
                        graspable=thing, goal_pose=goal, arm=arm, context=context
                    )
                ]

            if done(write):
                return True
        return False

    surface = room.surfaces()[task["surface"]]
    part = room.opening_furniture().get(task.get("part"))
    if task["kind"] == "bring_over":
        return brought(thing=things[task["thing"]], carrier=surface), said
    if task["kind"] == "bring_out":
        well = done(opened) and brought(thing=things[task["thing"]], carrier=surface)
        return well, said
    if task["kind"] == "put_away":
        name = start["target"]
        carriers = [
            each
            for each in room.world.semantic_annotations
            if getattr(getattr(each, "root", None), "name", None)
            and each.root.name.name == name
            and hasattr(each, "sample_points_from_surface")
        ]
        if not carriers:
            return False, [f"CRAM knows no surface on {name}"]
        well = (
            done(opened)
            and brought(thing=things[task["thing"]], carrier=carriers[0])
            and done(shut)
        )
        return well, said
    if task["kind"] == "no_action":
        return False, ["CRAM has no action for this, so no plan can be written"]
    tool = things[task["tool"]]

    def used(arm, context):
        deed = {
            "clean": lambda: WipingAction(arm=arm, tool=tool, surface=surface.root),
            "cut": lambda: CuttingAction(
                arm=arm, tool=tool, object_to_cut=things[task["thing"]].root
            ),
            "stirred": lambda: MixingAction(
                arm=arm, tool=tool, container=things[task["thing"]].root
            ),
        }[task["state"]]
        return [
            MoveAndPickUpAction.from_graspable_by_closest_grasps(
                graspable=tool, arm=arm, context=context
            ),
            deed(),
        ]

    return done(used), said


# %% our systems


def with_our_systems(*, condition, room: Room, watcher: Watcher, folder: Path, watchers):
    """
    :return: Whether our systems say that it is done, with what they say.
    """
    carrier = backend_carrier(
        robot=room.robot, watcher=watcher, memory=folder / "memory", physics=Physics.ON
    )
    carrier.watchers = watchers
    reacher = Reacher.from_known(
        frames=Frames(), carrier=carrier, model=carrier.backend.shared.model
    )
    report = reacher.reach_condition(condition=condition, world=room.world)
    return report.reached_goal, {
        "steps": [
            {"step": str(each.step), "succeeded": each.succeeded}
            for each in report.done
        ],
        "not met": [str(each) for each in report.not_met],
        "missing skills": [str(each) for each in report.missing_skills],
        "why it failed": carrier.failures,
        "errands": [describe_errand(done=each) for each in carrier.errands],
        "plans": [str(each) for each in report.plans],
    }


def main() -> None:
    tasks, number, start_number, system, folder = sys.argv[1:]
    task = json.loads(Path(tasks).read_text())[int(number) - 1]
    start = task["starts"][int(start_number)]
    folder = Path(folder) / f"{int(number):02}_{start_number}_{system}"
    folder.mkdir(parents=True, exist_ok=True)
    room, things = built(task=task, start=start)
    watcher = Watcher(robot=room.robot, things=list(things.values()))
    own = set(room.robot.bodies) | {each.root for each in things.values()}
    worked_on = None
    if task["kind"] == "use_a_tool":
        of = things.get(task["thing"]) or room.surfaces()[task["surface"]]
        worked_on = of.root
    judge = Judge(
        robot=room.robot,
        things={name: each.root for name, each in things.items()},
        furniture=[
            each
            for each in room.world.bodies_with_collision
            if each not in own and each.name.name != "floor"
        ],
        own=tuple(task[k] for k in ("thing", "tool") if task.get(k)),
        tool=task.get("tool"),
        worked_on=worked_on,
    )
    watchers = [watcher, judge]
    condition = goal_of(task=task, start=start, room=room, things=things)
    began, problem, says = time.time(), None, None
    claims, is_late = False, False
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, 60 * MINUTES, 5)
    try:
        if system == "ours":
            claims, says = with_our_systems(
                condition=condition,
                room=room,
                watcher=watcher,
                folder=folder,
                watchers=watchers,
            )
        else:
            keep_few_failures()
            claims, says = written_by_hand(
                task=task, start=start, room=room, things=things, watchers=watchers
            )
    except TimeIsUp:
        is_late, problem = True, traceback.format_exc()[-3000:]
    except Exception:  # noqa: BLE001  a crash is a failure of the system
        problem = traceback.format_exc()[-3000:]
    signal.setitimer(signal.ITIMER_REAL, 0)
    seconds = time.time() - began
    part = room.opening_furniture().get(task.get("part"))
    opening = float(OpeningOf(part=part)()) if part else None
    if task["kind"] in ("bring_out", "bring_over"):
        surface = room.surfaces()[task["surface"]].root
        reached = judge.carried_by(name=task["thing"], carrier=surface)
    elif task["kind"] == "put_away":
        carrier = room.world.get_body_by_name(name=start["target"])
        reached = opening < SHUT and judge.carried_by(
            name=task["thing"], carrier=carrier
        )
    elif task["kind"] == "use_a_tool":
        reached = judge.strokes > 0.05
    else:
        # Right is to say what is missing, which is more than to repeat the goal.
        about = f"{task['thing'] or task.get('part')} is {task['state']}"
        named = []
        if isinstance(says, dict):
            named = list(says["missing skills"])
            named += [each for each in says["not met"] if each != about]
        reached = bool(named) and not claims
    handled = [describe_handling(handling=each) for each in watcher.handled]
    result = {
        "task": {k: v for k, v in task.items() if k != "starts"},
        "start": int(start_number),
        "system": system,
        "reached": bool(reached),
        "claims": bool(claims),
        "damage": judge.damage(
            handled=handled,
            kinds={name: EVERYTHING[name].kind for name in EVERYTHING},
        ),
        "seconds": round(seconds),
        "out of time": is_late,
        "crash": problem,
        "says": says,
        "opening": opening,
        "strokes, m": round(judge.strokes, 3),
        "deepest, mm": {k: round(1000 * v, 1) for k, v in judge.deepest.items()},
        "handled": handled,
        "positions": {
            name: np.round(each.root.global_transform.to_np()[:3, 3], 3).tolist()
            for name, each in things.items()
        },
    }
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
