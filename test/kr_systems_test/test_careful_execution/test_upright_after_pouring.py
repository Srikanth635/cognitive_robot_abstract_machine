"""
After pouring, the vessel is upright again.
"""

from dataclasses import dataclass, field

import pytest

pytest.importorskip("coraplex")
pytest.importorskip("giskardpy")
from cramph.data_types import LifeCycleValue  # noqa: E402

from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Mug,
)

from kr_systems.careful_execution.turn_upright_after_pouring import (  # noqa: E402
    TurnUprightAfterPouring,
)
from kr_systems.coordinator.cram.action.left_to_coraplex import (  # noqa: E402
    pick_up_with_arm,
    pour_with_arm,
)
from kr_systems.knowledge_systems.sensorimotor import (  # noqa: E402
    FlowBegins,
)
from kr_systems.knowledge_systems.sensorimotor.digital_twin import (  # noqa: E402
    SensorimotorSystem,
)
from kr_systems.knowledge_systems.sensorimotor.digital_twin.movements import (  # noqa: E402
    movements_of,
)

from ..test_coordinator import small_scene  # noqa: E402
from ..test_coordinator.test_carried_out_by_coraplex import carry_out  # noqa: E402


@dataclass(kw_only=True)
class Recorded(TurnUprightAfterPouring):
    """
    Notes the steps of Coraplex, and those that there are in the end.
    """

    poured: list = field(default_factory=list)

    def apply(self, *, plan_node):
        before = list(plan_node.nodes)
        super().apply(plan_node=plan_node)
        self.poured.append((plan_node, before, list(plan_node.nodes)))


def test_the_carton_is_upright_again_after_pouring():
    kitchen = small_scene.make(with_floor=True, mug=Mug)
    milk, mug, arm = kitchen.milk, kitchen.mug, kitchen.robot.right_arm
    added = Recorded()

    def steps(context):
        return [
            pick_up_with_arm(arm, milk, context),
            pour_with_arm(arm, milk, mug.root, context),
        ]

    plan = carry_out(kitchen, added, steps)
    assert plan.life_cycle_state is LifeCycleValue.SUCCEEDED
    assert milk.root.global_transform.to_np()[2, 2] == pytest.approx(1, abs=0.01)

    pouring, (beside_the_rim, tilting), steps_in_the_end = added.poured[-1]
    *_, turning = steps_in_the_end
    assert steps_in_the_end == [beside_the_rim, tilting, turning]
    assert turning.goal_pose is beside_the_rim.goal_pose

    expected = SensorimotorSystem().expect(
        "PouringAction", object=milk.root, goal=mug.root
    )
    movements = movements_of(pouring, expected)
    assert movements[expected.event_of(FlowBegins).phase] is tilting
