"""
Whoever follows an action of a plan says what the thing stands on and where it goes, so
that it can be seen whether it gets there.
"""

from dataclasses import dataclass
from types import SimpleNamespace as Some

import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from coraplex.robot_plans.actions.composite.tool_based import (  # noqa: E402
    PouringAction,
)
from coraplex.robot_plans.actions.composite.transporting import (  # noqa: E402
    TransportAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction  # noqa: E402
from coraplex.robot_plans.actions.core.placing import PlaceAction  # noqa: E402
from cramph.data_types import LifeCycleValue  # noqa: E402
from krrood_spatial_math.spatial_types import (  # noqa: E402
    HomogeneousTransformationMatrix3Dimensional as Transform,
)
from semantic_digital_twin.datastructures.prefixed_name import (  # noqa: E402
    PrefixedName,
)
from semantic_digital_twin.semantic_annotations.mixins import (  # noqa: E402
    HasFillLevel,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Milk,
    MilkCarton,
    Table,
)
from semantic_digital_twin.specifications.connections import (  # noqa: E402
    Connection6DoFSpecification,
)
from semantic_digital_twin.world import World  # noqa: E402
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402
from semantic_digital_twin.world_description.world_entity import Body  # noqa: E402

from kr_systems.coordinator.cram.systems.learning import SceneFollower  # noqa: E402
from kr_systems.knowledge_systems.image_schemas import ImageSchemas  # noqa: E402
from kr_systems.world.world_agent import WorldAgent  # noqa: E402

ON_THE_TABLE, IN_THE_AIR, ON_THE_OTHER = (0, 0, 0.1505), (0, 0, 0.5), (3, 0, 0.1505)


def at(*, place):
    x, y, z = place
    return Transform.from_xyz_rpy(x=x, y=y, z=z)


@pytest.fixture
def room():
    """
    Two tables, and milk on the first.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=Body(name=PrefixedName(name="root"))
        )
    made = {
        name: kind.create_with_new_body_in_world(
            name=name,
            world=world,
            scale=Scale(x=size, y=size, z=0.1),
            world_root_T_self=at(place=place),
            parent_connection_specification=Connection6DoFSpecification(),
        )
        for name, kind, size, place in (
            ("table", Table, 1, (0, 0, 0.05)),
            ("other_table", Table, 1, (3, 0, 0.05)),
            ("milk", Milk, 0.06, ON_THE_TABLE),
        )
    }
    return Some(world=world, **made)


def follower_of(room, action, *, goes_to=None):
    """
    :param goes_to: Where the thing is to be put, if that was decided.
    """
    places = None
    if goes_to is not None:
        places = Some(option_behind=lambda *, pose: Some(thing=goes_to))
    one = Some(
        action=action,
        arm=Some(end_effector="hand", _robot="robot"),
        thing=room.milk,
        open=None if places is None else "goal_pose",
        places=places,
        source=Some(is_simulation=False),
        world=WorldAgent(world=room.world),
        follower=Some(
            node=Some(goal_pose="a pose", life_cycle_state=LifeCycleValue.RUNNING)
        ),
    )
    return SceneFollower(system=ImageSchemas(), one=one)


def put(room, place):
    room.milk.root.parent_connection.origin = Transform.from_xyz_rpy(
        x=place[0], y=place[1], z=place[2], reference_frame=room.world.root
    )


def participants(follower):
    follower.after_tick(executor=Some(time=0.0))
    return follower.following.event.participants


def test_what_is_taken_stands_on_something(room):
    assert participants(follower_of(room, PickUpAction))["support"] is room.table


def test_what_is_carried_leaves_one_thing_for_another(room):
    follower = follower_of(room, TransportAction, goes_to=room.other_table)
    named = participants(follower)
    assert named["support"] is room.table
    assert named["other support"] is room.other_table


def test_what_is_let_go_in_the_air_was_not_put_down(room):
    put(room, IN_THE_AIR)
    follower = follower_of(room, PlaceAction, goes_to=room.other_table)
    participants(follower)
    follower.one.follower.node.life_cycle_state = LifeCycleValue.SUCCEEDED
    follower.after_tick(executor=Some(time=1.0))
    assert follower.following.summary.missing == ["Support(object, support)"]


def test_what_was_put_down_is_seen_there(room):
    put(room, IN_THE_AIR)
    follower = follower_of(room, PlaceAction, goes_to=room.other_table)
    participants(follower)
    put(room, ON_THE_OTHER)
    follower.one.follower.node.life_cycle_state = LifeCycleValue.SUCCEEDED
    follower.after_tick(executor=Some(time=1.0))
    assert "Support(object, support)" in follower.following.summary.at_the_end


@dataclass(eq=False, kw_only=True)
class CartonWithLevel(MilkCarton, HasFillLevel):
    """
    A carton whose level is measured.
    """


def test_what_is_poured_is_what_is_in_the_vessel(room):
    follower = follower_of(room, PouringAction)
    assert participants(follower)["contents"] == "contents"
    with room.world.modify_world():
        carton = CartonWithLevel(root=room.milk.root)
        room.world.add_semantic_annotation(semantic_annotation=carton)
    carton.initialize_fill_level(initial_fill=0.5)
    follower = follower_of(room, PouringAction)
    assert participants(follower)["contents"] is carton.fill_connection.child


def test_what_a_real_robot_does_is_no_simulation(room):
    follower = follower_of(room, PickUpAction)
    participants(follower)
    assert not follower.following.summary.is_simulation
