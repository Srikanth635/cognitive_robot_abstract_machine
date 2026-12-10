"""
The edge of what a thing rests on nearest the thing, found on the collision shapes of
the PR2 apartment with its tableware, and told by the belief state.
"""

from __future__ import annotations

import numpy as np
import pytest
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate

from llm_reasoner.belief_state.poses import PoseKey
from llm_reasoner.belief_state.support_edges import EdgeOfSupport, SupportEdgeFinder
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    DescribeSupportEdge,
    SupportEdgeMethod,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)


# %% the plate on the kitchen island
@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: A belief state over the PR2 in the apartment with its tableware.
    """
    return BeliefState(world=Pr2InApartmentWithTableware().create_world())


@pytest.fixture(scope="module")
def plate(belief_state: BeliefState) -> Plate:
    """
    :return: The plate on the kitchen island.
    """
    (plate,) = [
        plate
        for plate in belief_state.world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    return plate


@pytest.fixture(scope="module")
def edge(belief_state: BeliefState, plate: Plate) -> EdgeOfSupport:
    """
    :return: The edge of the island's top nearest the plate.
    """
    return SupportEdgeFinder(world=belief_state.world).edge_nearest(body=plate.root)


# %% the edge
def test_the_support_is_a_body_the_thing_rests_on(
    belief_state: BeliefState, plate: Plate, edge: EdgeOfSupport
) -> None:
    assert edge.support in belief_state.relations.supporting_bodies(body=plate.root)


def test_the_top_is_where_the_thing_rests(plate: Plate, edge: EdgeOfSupport) -> None:
    plate_shape = plate.root.collision.combined_mesh.copy().apply_transform(
        plate.root.global_transform.to_np()
    )
    assert edge.top_height == pytest.approx(float(plate_shape.bounds[0][2]), abs=0.005)


def test_no_part_of_the_supports_top_reaches_beyond_the_edge_in_its_direction(
    edge: EdgeOfSupport,
) -> None:
    support_shape = edge.support.collision.combined_mesh.copy().apply_transform(
        edge.support.global_transform.to_np()
    )
    top = support_shape.vertices[
        support_shape.vertices[:, 2] >= edge.top_height - 0.005
    ]

    assert float((top[:, :2] @ edge.direction).max()) == pytest.approx(
        float(edge.edge_point @ edge.direction), abs=1e-6
    )
    assert np.linalg.norm(edge.direction) == pytest.approx(1.0)


def test_a_drag_longer_than_the_gap_leaves_the_thing_standing_over_the_edge_by_the_rest(
    edge: EdgeOfSupport,
) -> None:
    assert edge.gap > 0.0
    assert edge.overhang_after_drag(drag_distance=edge.gap + 0.04) == pytest.approx(
        0.04
    )


def test_a_body_resting_on_nothing_has_no_support(belief_state: BeliefState) -> None:
    (robot,) = belief_state.world.get_semantic_annotations_by_type(PR2)
    (fingertip, *_) = robot.left_arm.end_effector.fingers[0].bodies

    assert SupportEdgeFinder(world=belief_state.world).support(body=fingertip) is None


# %% what the belief state tells of it
def test_the_edge_is_told_with_the_support_by_its_handle(
    belief_state: BeliefState, plate: Plate, edge: EdgeOfSupport
) -> None:
    handles = belief_state.handles
    plate_handle = handles.handle_of(individual=plate)

    told = (
        DescribeSupportEdge(belief_state=belief_state)
        .run(arguments={BeliefStateInputKey.HANDLE: plate_handle})
        .content
    )

    assert told == {
        BeliefStateResultKey.THING: plate_handle,
        BeliefStateResultKey.SUPPORT_EDGE: GradedValue(
            value={
                BeliefStateResultKey.SUPPORT: handles.handle_of(
                    individual=edge.support
                ),
                BeliefStateResultKey.TOP_HEIGHT: edge.top_height,
                BeliefStateResultKey.EDGE_POINT: {
                    PoseKey.X: float(edge.edge_point[0]),
                    PoseKey.Y: float(edge.edge_point[1]),
                },
                BeliefStateResultKey.DIRECTION: {
                    PoseKey.X: float(edge.direction[0]),
                    PoseKey.Y: float(edge.direction[1]),
                },
                BeliefStateResultKey.GAP: edge.gap,
            },
            grade=EvidenceGrade.DERIVED,
            setup=ValueSetup(method=SupportEdgeMethod.ON_THE_COLLISION_SHAPES),
        ).to_statement(),
    }
