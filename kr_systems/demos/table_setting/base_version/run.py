"""
Sets one of the two tables from the environment of ``scene.py``, with our systems::

    python run.py dinner 1 results
    python run.py dinner 1 results HSRB

The goal is all that our systems are given.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scene import SpreadOut

warnings.filterwarnings("ignore")

from judge import INTO_FURNITURE, INTO_LOOSE, TOO_HARD, Judge  # noqa: E402
from krrood.entity_query_language.factories import a  # noqa: E402
from kr_systems.knowledge_systems.frames.digital_twin import Frames  # noqa: E402
from set_table_with_pr2 import (  # noqa: E402
    Kitchen,
    Physics,
    backend_carrier,
    describe_errand,
    describe_handling,
    draw,
)
from stock import ROBOTS, floor_height_below  # noqa: E402
from watching import Watcher  # noqa: E402
from kr_systems.world.world_agent import HasWholeFootOn  # noqa: E402

from kr_systems.planner.execution.carrying_out import TableSetter  # noqa: E402
from kr_systems.planner.table_setting.comparison import Comparison  # noqa: E402
from kr_systems.planner.table_setting.goals import BreakfastTable, SetTable  # noqa: E402
from kr_systems.planner.table_setting.possible_tables import PossibleTables  # noqa: E402
from kr_systems.planner.table_setting.settings import SettingsFromFrames  # noqa: E402

GOALS = {"dinner": SetTable, "breakfast": BreakfastTable}

MINUTES = 60
"""
How long a run may take.

After that it is judged as it stands.
"""

TOO_TILTED = 45.0
"""
How far a thing may lean, in degrees.
"""


class TimeIsUp(BaseException):
    """
    Is no failure of a step, so that nobody takes it for one and goes on.
    """


def stop(*_) -> None:
    raise TimeIsUp()


@dataclass(kw_only=True)
class JudgeOfEverything(Judge):
    """
    Counts a hand in a loose thing only while that thing is not just being taken or let
    go, since the hand has to touch it then.
    """

    around: int = 300
    """
    How many ticks before it is held and after that a hand may touch a thing.
    """

    depths: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    held_at: dict[str, list[int]] = field(default_factory=dict)

    def after_tick(self, *, executor) -> None:
        super().after_tick(executor=executor)
        if self._ticks % self.every == 0:
            for name in self.in_hands():
                self.held_at.setdefault(name, []).append(self._ticks)

    def _look_at(self, *, body, name: str, points, low, high) -> None:
        before = self.deepest.pop(name, 0.0)
        super()._look_at(body=body, name=name, points=points, low=low, high=high)
        now = self.deepest.get(name, 0.0)
        if name in self.things:
            if now:
                self.depths.setdefault(name, []).append((self._ticks, now))
            return
        if max(now, before):
            self.deepest[name] = max(now, before)

    def bumped(self) -> dict[str, float]:
        """
        :return: How deep something was in what, in m, where that is too deep.
        """
        found = {k: v for k, v in self.deepest.items() if v > INTO_FURNITURE}
        for name, depths in self.depths.items():
            held = np.array(self.held_at.get(name, []))
            other = [
                depth
                for tick, depth in depths
                if not len(held) or np.abs(held - tick).min() > self.around
            ]
            if max(other, default=0.0) > INTO_LOOSE:
                found[name] = max(other)
        return found


def main() -> None:
    meal, number, folder = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    folder.mkdir(parents=True, exist_ok=True)
    robot_type = ROBOTS[sys.argv[4] if len(sys.argv) > 4 else "PR2"]
    kitchen = Kitchen.create_apartment(
        robot_type=robot_type, floor_height=floor_height_below(robot_type=robot_type)
    )
    scene = SpreadOut(kitchen=kitchen, number=number)
    scene.fill()
    scene.draw(path=folder / "before.png")
    world, things = kitchen.world, scene.things()
    before = {k: v.root.global_transform.to_np()[:3, 3] for k, v in things.items()}
    settings = SettingsFromFrames(frames=Frames())
    possible = PossibleTables(world=world, settings=settings, meals=(meal,))
    goal = a(GOALS[meal])(people=2, table=...).from_(domain=possible.goals).first()
    robot = kitchen.robot
    watcher = Watcher(robot=robot, things=list(things.values()))
    own = {*robot.bodies, *(each.root for each in things.values())}
    judge = JudgeOfEverything(
        robot=robot,
        things={name: each.root for name, each in things.items()},
        furniture=[
            each
            for each in world.bodies_with_collision
            if each not in own and each.name.name != "floor"
        ],
    )
    carrier = backend_carrier(
        robot=robot, watcher=watcher, memory=folder / "memory", physics=Physics.ON
    )
    carrier.watchers = [watcher, judge]
    setter = TableSetter(settings=settings, carrier=carrier)
    print("BEGINS", time.strftime("%X"), flush=True)
    began, problem, report, is_late = time.time(), None, None, False
    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, 60 * MINUTES, 5)
    try:
        report = setter.reach(goal=goal)
    except TimeIsUp:
        is_late, problem = True, traceback.format_exc()[-3000:]
    except Exception:  # noqa: BLE001  a crash is a failure of the system
        problem = traceback.format_exc()[-3000:]
    signal.setitimer(signal.ITIMER_REAL, 0)
    seconds = time.time() - began

    comparison = Comparison(goal=goal, settings=settings)
    missing = [str(each) for each in comparison.missing()]
    table = goal.table
    sticks_out = [
        each.root.name.name
        for each in comparison.things_on_table()
        if not HasWholeFootOn(thing=each, furniture=table)()
    ]
    handled = [describe_handling(handling=each) for each in watcher.handled]
    damage = [f"{1000 * v:.0f} mm into {k}" for k, v in judge.bumped().items()]
    for each in handled:
        if each["most tilted, degrees"] > TOO_TILTED:
            damage.append(f"{each['thing']} tilted {each['most tilted, degrees']}")
        if each["set down at, m/s"] > TOO_HARD:
            damage.append(f"{each['thing']} set down at {each['set down at, m/s']}")
    after = {k: v.root.global_transform.to_np()[:3, 3] for k, v in things.items()}
    names = {each["thing"] for each in handled}
    result = {
        "meal": meal,
        "robot": robot_type.__name__,
        "environment": number,
        "reached": not missing and not sticks_out,
        "claims": bool(report and report.reached_goal),
        "wanted": len(comparison.wanted),
        "missing": missing,
        "sticks out": sticks_out,
        "damage": damage,
        "moved without being carried": [
            k
            for k in things
            if k not in names and np.linalg.norm(after[k] - before[k]) > 0.01
        ],
        "seconds": round(seconds),
        "out of time": is_late,
        "crash": problem,
        "steps": [
            {"step": str(each.step), "succeeded": each.succeeded}
            for each in (report.done if report else [])
        ],
        "not met": [str(each) for each in (report.not_met if report else [])],
        "why it failed": carrier.failures,
        "errands": [describe_errand(done=each) for each in carrier.errands],
        "handled": handled,
        "stood on": scene.stands_where,
        "positions": {k: np.round(v, 3).tolist() for k, v in after.items()},
    }
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    plans = [str(each) for each in (report.plans if report else [])]
    (folder / "plans.py").write_text("\n\n\n".join(plans) + "\n")
    draw(comparison=comparison, path=folder / "table.png")
    print(json.dumps(result, indent=1))
    sys.stdout.flush()
    # The simulation leaves threads behind that would keep the process alive.
    os._exit(0)


if __name__ == "__main__":
    main()
