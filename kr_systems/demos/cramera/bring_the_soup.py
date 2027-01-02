"""
Lets an HSR bring the tomato soup from the kitchen island to the dining table, while
CRAMERA shows the robot and, in its tab "Plan resolution", what our systems decide::

    cramera --no-browser --port 8712
    CRAM_ASK_NOTHING_NEW=1 CRAM_ANSWERS=answers python bring_the_soup.py results

Then open ``http://127.0.0.1:8712/?live=http://127.0.0.1:8765&panel=resolutions``.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path

sys.path[:0] = [
    str(Path(__file__).parents[1] / "table_setting" / each)
    for each in ("base_version", "", "unseen")
]

from cramera_bridge.visualization import LiveVisualization  # noqa: E402
from krrood.entity_query_language.factories import a, literal  # noqa: E402
from scene import SpreadOut  # noqa: E402
from semantic_digital_twin.reasoning.predicates import SupportedBy  # noqa: E402
from semantic_digital_twin.robots.hsrb import HSRB  # noqa: E402
from set_table_with_pr2 import Kitchen, Physics, backend_carrier  # noqa: E402
from stock import floor_height_below  # noqa: E402
from watching import Watcher  # noqa: E402

from kr_systems.cramera import PublishedDecisions  # noqa: E402
from kr_systems.knowledge_systems.frames.digital_twin import Frames  # noqa: E402
from kr_systems.planner.execution.carrying_out import Reacher  # noqa: E402
from kr_systems.planner.table_setting.goals import SetTable  # noqa: E402
from kr_systems.planner.table_setting.possible_tables import (  # noqa: E402
    PossibleTables,
)
from kr_systems.planner.table_setting.settings import SettingsFromFrames  # noqa: E402


def main() -> None:
    """
    Bring the soup, and keep the viewer's connection open until Enter is pressed.
    """
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
    folder = Path(sys.argv[1])
    kitchen = Kitchen.create_apartment(
        robot_type=HSRB, floor_height=floor_height_below(robot_type=HSRB)
    )
    # The saved answers are for lot 2.
    scene = SpreadOut(kitchen=kitchen, number=2)
    scene.fill()
    world, things = kitchen.world, scene.things()
    soup = things["tomato_soup"]
    frames = Frames()
    possible = PossibleTables(
        world=world, settings=SettingsFromFrames(frames=frames), meals=("dinner",)
    )
    goal = a(SetTable)(people=2, table=...).from_(domain=possible.goals).first()
    live = LiveVisualization(world=world).start()
    print(f"CRAMERA can read {live.url()}", flush=True)

    watcher = Watcher(robot=kitchen.robot, things=list(things.values()))
    carrier = backend_carrier(
        robot=kitchen.robot,
        watcher=watcher,
        memory=folder / "memory",
        physics=Physics.ON,
    )
    decisions = PublishedDecisions(
        memory=carrier.backend.memory, publisher=live.publisher
    )
    carrier.watchers += [live.progress(), decisions]
    report = Reacher.from_known(frames=frames, carrier=carrier).reach_condition(
        condition=SupportedBy(
            supported=literal(soup).root, supporting=literal(goal.table).root
        ),
        world=world,
    )
    print(f"The soup is on the table: {report.reached_goal}", flush=True)
    input("Press Enter to stop.")
    live.stop()
    # The simulation leaves threads behind that would keep the process alive.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
