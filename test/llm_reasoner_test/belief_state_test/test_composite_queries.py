"""
Tests of the belief state's composite queries on the pouring scene: where the contents
of a source can be poured, answered as one query over the conditions the relation
queries decide.
"""

from __future__ import annotations

import trimesh
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Container
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.composite_queries import CompositeQueries
from llm_reasoner.belief_state.world import BeliefState

from ..development_world.pouring_scene import PouringScene


# %% helpers
def composites_of(scene: PouringScene) -> CompositeQueries:
    """
    :return: The composite queries of a belief state over the scene's world.
    """
    return BeliefState(world=scene.world).composites


def lift(*, scene: PouringScene, thing: HasRootBody, height: float) -> None:
    """
    Moves the thing straight up by the height, in metres, off what it rests on.
    """
    lifted = thing.root.global_transform.to_np()
    lifted[2, 3] += height
    thing.root.parent_connection.origin = HomogeneousTransformationMatrix(
        lifted, reference_frame=scene.world.root
    )


def prop_up(
    *,
    scene: PouringScene,
    thing: HasRootBody,
    prop_size: float = 0.05,
    sunk_depth: float = 0.001,
) -> Body:
    """
    Puts a box with sides of the prop size under the thing, its top sunk by the sunk
    depth into the thing's bottom so that the thing rests on it; both in metres.

    :return: The box.
    """
    corners = trimesh.transform_points(
        trimesh.bounds.corners(thing.root.collision.combined_mesh.bounds),
        thing.root.global_transform.to_np(),
    )
    centre = (corners.min(axis=0) + corners.max(axis=0)) / 2
    shapes = ShapeCollection([Box(scale=Scale(prop_size, prop_size, prop_size))])
    prop = Body(name=PrefixedName("prop"), collision=shapes, visual=shapes)
    with scene.world.modify_world():
        scene.world.add_kinematic_structure_entity(prop)
        scene.world.add_connection(
            FixedConnection(
                parent=scene.world.root,
                child=prop,
                parent_T_connection_expression=(
                    HomogeneousTransformationMatrix.from_xyz_rpy(
                        centre[0],
                        centre[1],
                        corners.min(axis=0)[2] - prop_size / 2 + sunk_depth,
                        reference_frame=scene.world.root,
                    )
                ),
            )
        )
    return prop


# %% where to pour
class TestPourDestinations:
    def test_the_bowl_is_the_destination_of_the_cup_on_the_counter(self, pouring_scene):
        destinations = composites_of(pouring_scene).pour_destinations(
            source=pouring_scene.cup
        )
        assert destinations == [pouring_scene.bowl]

    def test_the_bowl_is_the_destination_of_the_cup_in_the_gripper(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        assert composites_of(scene).pour_destinations(source=scene.cup) == [scene.bowl]

    def test_the_source_is_never_its_own_destination(self, pouring_scene):
        destinations = composites_of(pouring_scene).pour_destinations(
            source=pouring_scene.bowl
        )
        assert destinations == [pouring_scene.cup]

    def test_a_container_the_robot_holds_is_no_destination(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        prop = prop_up(scene=scene, thing=scene.cup)
        relations = BeliefState(world=scene.world).relations
        assert relations.supporting_bodies(body=scene.cup.root) == [prop]
        assert composites_of(scene).pour_destinations(source=scene.bowl) == []

    def test_a_container_resting_on_nothing_is_no_destination(self, pouring_scene):
        lift(scene=pouring_scene, thing=pouring_scene.bowl, height=0.1)
        destinations = composites_of(pouring_scene).pour_destinations(
            source=pouring_scene.cup
        )
        assert destinations == []

    def test_only_containers_are_destinations(self, pouring_scene):
        belief_state = BeliefState(world=pouring_scene.world)
        containers = belief_state.source.individuals_of(kind=Container)
        destinations = belief_state.composites.pour_destinations(
            source=pouring_scene.milk
        )
        assert destinations == containers
        assert destinations == [pouring_scene.cup, pouring_scene.bowl]
