"""
What a failure of an action says about its cause, as data that refers to the world only
by ids.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
from coraplex.plans.failures import (
    MotionExceededSimulationTimeLimit,
    MotionViolatedCollisionAvoidance,
    MotionWasInfeasible,
    PlanFailure,
)
from giskardpy.motion_statechart.exceptions import CollisionViolatedError
from giskardpy.qp.exceptions import InfeasibleException
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.collision_checking.collision_variable_managers import (
    ViolatedCollision,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.failure_details import (
    BodiesTooClose,
    FailureCause,
    InfeasibleMotion,
    SimulationTimeLimit,
    TooCloseContact,
)


# %% causes read from failures
def test_a_plan_that_ran_too_long_is_explained_by_its_time_limit() -> None:
    failure = MotionExceededSimulationTimeLimit(time_limit=timedelta(seconds=40))

    cause = FailureCause.from_failure(failure=failure)

    assert cause == SimulationTimeLimit(time_limit=failure.time_limit.total_seconds())


def test_an_infeasible_motion_is_explained_by_what_the_solver_reported() -> None:
    failure = MotionWasInfeasible(
        infeasibility=InfeasibleException(solver_status="primal infeasible")
    )

    cause = FailureCause.from_failure(failure=failure)

    assert cause == InfeasibleMotion(solver_status=failure.infeasibility.solver_status)


def test_bodies_too_close_are_explained_by_their_ids_and_distances() -> None:
    gripper = Body(name=PrefixedName("gripper"))
    counter = Body(name=PrefixedName("counter"))
    violation = ViolatedCollision(
        closest_points=ClosestPoints(
            body_a=gripper,
            body_b=counter,
            distance=0.01,
            root_P_point_on_body_a=np.zeros(4),
            root_P_point_on_body_b=np.zeros(4),
            root_V_contact_normal_from_b_to_a=np.zeros(4),
        ),
        violated_distance=0.05,
    )
    failure = MotionViolatedCollisionAvoidance(
        violation=CollisionViolatedError(violated_collisions=[violation])
    )

    cause = FailureCause.from_failure(failure=failure)

    assert cause == BodiesTooClose(
        contacts=[
            TooCloseContact(
                body_a_id=gripper.id,
                body_b_id=counter.id,
                distance=violation.closest_points.distance,
                violated_distance=violation.violated_distance,
            )
        ],
        moving_degree_of_freedom_ids=[],
    )


def test_a_failure_of_a_kind_without_a_known_cause_has_none() -> None:
    assert FailureCause.from_failure(failure=PlanFailure()) is None
