"""
A thing is picked up and put down with nothing said but which thing it is. Coraplex
carries it out in the simulation without forces.
"""

import pytest
from kr_systems.coordinator import Coordinator
from kr_systems.coordinator.cram import PropertiesExpert
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.transporting import (
    MoveAndPickUpAction,
    MoveAndPlaceAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a
from kr_systems.language_model_backend import Basis, LanguageModelBackend, StopReason
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug, Table

from kr_systems.coordinator.cram.action.left_to_coraplex import CarryAndPour
from kr_systems.coordinator.cram.action.ways import FULL, WayName
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from ..test_coordinator import small_scene
from ..test_coordinator.test_carried_out_by_coraplex import CartonWithLevel, MugWithLevel
from ..test_coordinator.test_holding import ABOVE, SIDE, Prefers, on_a_floor, room, vessel

TABLE = "Table table"


class PrefersPlaces(Prefers):
    """
    Can also be asked where something goes.
    """

    def _left(self, text):
        left = text.split("options_left")[1].split("statements_and_facts")[0]
        if f"- {TABLE}" in left:
            self.left = TABLE, (f"on {TABLE}",)
            return super(Prefers, self)._left(text)
        if not any(f"- {each}:" in left for each in self.order):
            self.left = "none of them", ()
            return super(Prefers, self)._left(text)
        return super()._left(text)


@pytest.fixture
def scene():
    made = on_a_floor(room(Mug, vessel(height=0.18)))
    table = made.world.get_body_by_name(name="table")
    with made.world.modify_world():
        made.world.add_semantic_annotation(semantic_annotation=Table(root=table))
    return made


class WantsWays(PrefersPlaces):
    """
    Reads out of the first statement that some careful ways are asked for.
    """

    def __init__(self, *order, ways):
        super().__init__(*order)
        self.wanted_ways = ways

    def _means(self, text):
        answer = super()._means(text)
        free = {each["about"] for each in answer["nothing_to_mind"]}
        found = [each for each in self.wanted_ways if f"- {each}" in text]
        answer["nothing_to_mind"] = [
            each for each in answer["nothing_to_mind"] if each["about"] not in found
        ]
        assert free or not found
        answer["readings"] = [
            {
                "statement": "s1",
                "about": each,
                "says": "for",
                "cannot_be_undone": "no",
                "would_show": "nothing of that",
                "because": "it says so",
                "comes_from_this_option": "yes",
            }
            for each in found
        ]
        return answer


def backend_for(scene, *order):
    return LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[PropertiesExpert()]),
        model=PrefersPlaces(*order),
    )


def pick_up(thing, **more):
    return a(MoveAndPickUpAction)(
        pick_up=a(PickUpAction)(
            grasp_candidate=a(GraspCandidate)(graspable=thing, grasp_pose=...), **more
        )
    )


def put_down(thing):
    return a(MoveAndPlaceAction)(place=a(PlaceAction)(graspable=thing, goal_pose=...))


def carry_out(scene, backend, *steps, ahead=False):
    executor = KinematicallySimulatedPlanExecutor(
        context=scene.context, collision_avoidance=True
    )
    backend.join(executor=executor)
    ready = [
        ParkArmsAction(arms=scene.robot.all_arms),
        MoveTorsoAction(torso_state=TorsoState.HIGH),
    ]
    plan = Sequence(nodes=[*ready, *steps])
    if ahead:
        backend.think_ahead(plan=plan)
    chart = Statechart(context=executor.context)
    chart.add_node(node=plan)
    executor.compile(statechart=chart)
    return executor.attempt()


def test_a_mug_is_picked_up_and_put_down(scene):
    backend = backend_for(scene, SIDE, ABOVE)
    outcome = carry_out(scene, backend, pick_up(scene.thing), put_down(scene.thing))
    assert outcome.succeeded, outcome
    assert [each.one.step.ending is not None for each in backend.shared.thoughts] == [
        True,
        True,
    ]
    took, put = (each.one for each in backend.shared.thoughts)
    assert took.follower.ran["grasp_candidate"] == SIDE
    assert put.follower.ran["goal_pose"] == TABLE
    body = scene.thing.root
    assert body.parent_kinematic_structure_entity is scene.world.root
    assert not backend.memory.stops


def test_it_can_think_before_the_robot_begins(scene):
    backend = backend_for(scene, SIDE, ABOVE)
    asked = []
    model = backend.shared.model
    begins = model.answer

    def noted(question):
        asked.append(scene.world.state.version)
        return begins(question)

    model.answer = noted
    outcome = carry_out(
        scene, backend, pick_up(scene.thing), put_down(scene.thing), ahead=True
    )
    assert outcome.succeeded, outcome
    took, _ = (each.one for each in backend.shared.thoughts)
    assert took.followed_by is PlaceAction
    assert len({*asked}) == 1, "nobody is asked once the robot moves"


def test_it_pours_until_the_mug_is_as_full_as_wanted():
    scene = small_scene.make(with_floor=True, carton=CartonWithLevel, mug=MugWithLevel)
    milk, mug = scene.milk, scene.mug
    milk.initialize_fill_level(initial_fill=0.9)
    mug.initialize_fill_level(initial_fill=0.0)
    mug.receive_outflow_from(source=milk)
    into = "MugWithLevel mug"
    model = WantsWays(SIDE, into, ways=[WayName.STOP_AT_THE_LEVEL])
    backend = LanguageModelBackend(
        robot=scene.robot,
        coordinator=Coordinator(experts=[PropertiesExpert()]),
        model=model,
    )
    pour = a(CarryAndPour)(
        pour=a(PouringAction)(source_container=milk, target_container=...)
    )
    outcome = carry_out(scene, backend, pick_up(milk, arm=scene.robot.right_arm), pour)
    assert outcome.succeeded, outcome
    poured = backend.shared.thoughts[1].one
    assert poured.follower.ran["target_container"] == into
    assert poured.follower.ran[WayName.STOP_AT_THE_LEVEL] is True
    assert mug.fill_level == pytest.approx(FULL, abs=0.05)
