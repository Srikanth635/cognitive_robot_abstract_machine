"""
Tests of the tools a model asks the belief state by, on the pouring scene: each answers
what its capability answers, as data, and states what is wrong with a call it cannot
answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Container,
    PouringCup,
)
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any

from llm_reasoner.agent import Agent
from llm_reasoner.belief_state.exceptions import HandleNamesOtherKind, UnknownKind
from llm_reasoner.belief_state.poses import PoseKey
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    BeliefStateToolCatalogue,
    BeliefStateToolFile,
    ListGraspCandidates,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import (
    GradedValue,
    GradedValueKey,
    ValueSetup,
)
from llm_reasoner.tools import ToolBox, ToolOutcome, ToolRequest
from llm_reasoner.world.exceptions import FactNotKnown, UnknownHandle
from llm_reasoner.world.facts import WorldFact

from ..development_world.pouring_scene import PouringScene, PouringSceneSetup
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering, finding
from .test_derived_quantities import belief_state_of, coarsely_derived


# %% a belief state asked through its tools
@dataclass(kw_only=True)
class AskedBeliefState:
    """
    A belief state over a scene, with the tools a model asks it by.
    """

    scene: PouringScene
    """
    The scene believed in.
    """

    belief_state: BeliefState
    """
    The belief state asked.
    """

    toolbox: ToolBox
    """
    The belief state's tools, as a model is offered them.
    """

    @classmethod
    def from_scene(
        cls, scene: PouringScene, fill_share: float = 0.5
    ) -> AskedBeliefState:
        """
        :return: A belief state over the scene whose cup holds milk to the share, its
            quantities derived on coarse voxels.
        """
        belief_state = belief_state_of(scene, fill_share=fill_share)
        belief_state.derived = coarsely_derived(belief_state)
        tools = BeliefStateToolCatalogue(belief_state=belief_state).tools()
        return cls(scene=scene, belief_state=belief_state, toolbox=ToolBox(tools=tools))

    def handle_of(self, individual: Any) -> str:
        """
        :return: The handle the belief state names the individual by.
        """
        return self.belief_state.handles.handle_of(individual=individual)

    def named(self, individuals: list[Any]) -> list[dict[str, str]]:
        """
        :return: The individuals as a tool names them.
        """
        return [
            {
                BeliefStateResultKey.HANDLE: self.handle_of(individual),
                BeliefStateResultKey.KIND: type(individual).__name__,
                BeliefStateResultKey.NAME: str(individual.name),
            }
            for individual in individuals
        ]

    def request(self, tool_file: BeliefStateToolFile, arguments: dict) -> ToolRequest:
        """
        :return: A model's call of the tool the file defines.
        """
        return ToolRequest(
            call_id=tool_file.stem, tool_name=tool_file.stem, arguments=arguments
        )

    def outcome(self, tool_file: BeliefStateToolFile, arguments: dict) -> ToolOutcome:
        """
        :return: What a model's call of the tool the file defines returns.
        """
        return self.toolbox.call(request=self.request(tool_file, arguments)).outcome

    def outcome_about(
        self, tool_file: BeliefStateToolFile, individual: Any
    ) -> ToolOutcome:
        """
        :return: What the tool returns when called with the handle of the individual.
        """
        return self.outcome(
            tool_file, {BeliefStateInputKey.HANDLE: self.handle_of(individual)}
        )


@pytest.fixture
def asked(pouring_scene: PouringScene) -> AskedBeliefState:
    return AskedBeliefState.from_scene(pouring_scene)


@pytest.fixture
def asked_with_held_cup(pouring_scene_with_held_cup: PouringScene) -> AskedBeliefState:
    return AskedBeliefState.from_scene(pouring_scene_with_held_cup)


# %% the catalogue
class TestCatalogue:
    def test_every_definition_file_has_its_tool(self, asked):
        tools = BeliefStateToolCatalogue(belief_state=asked.belief_state).tools()
        assert [tool.definition_file for tool in tools] == list(BeliefStateToolFile)

    def test_a_tool_is_called_by_the_name_of_its_file(self, asked):
        for tool in asked.toolbox.tools:
            assert tool.definition.name == tool.definition_file.stem

    def test_a_tool_takes_nothing_but_the_inputs_it_declares(self, asked):
        for tool in asked.toolbox.tools:
            schema = tool.definition.input_schema
            assert set(schema["properties"]) <= set(BeliefStateInputKey)
            assert set(schema["required"]) == set(schema["properties"])
            assert schema["additionalProperties"] is False

    def test_a_tool_requires_the_handle_of_each_individual_it_asks_about(self, asked):
        for tool in asked.toolbox.tools:
            handle_keys = {handle_input.key for handle_input in tool.handle_inputs}
            assert handle_keys <= set(tool.definition.input_schema["required"])

    @pytest.mark.parametrize(
        "tool_file",
        [
            BeliefStateToolFile.DESCRIBE_INDIVIDUAL,
            BeliefStateToolFile.DERIVE_CONTAINER_CAPACITY,
            BeliefStateToolFile.LIST_THINGS_RESTING_ON,
        ],
    )
    def test_an_answer_is_json_data(self, asked, tool_file: BeliefStateToolFile):
        content = asked.outcome_about(tool_file, asked.scene.cup).content
        assert json.loads(json.dumps(content)) == content


# %% individuals
class TestIndividuals:
    def test_the_kinds_are_those_telling_the_worlds_individuals_apart(self, asked):
        by_kind_name = asked.belief_state.source.individuals_by_kind_name()
        outcome = asked.outcome(BeliefStateToolFile.LIST_KINDS, {})
        assert outcome == ToolOutcome(
            content={
                BeliefStateResultKey.KINDS: [
                    {
                        BeliefStateResultKey.KIND: kind_name,
                        BeliefStateResultKey.INDIVIDUAL_COUNT: len(individuals),
                    }
                    for kind_name, individuals in by_kind_name.items()
                ]
            }
        )

    def test_the_individuals_of_a_kind_are_named_by_handle_with_their_own_kind(
        self, asked
    ):
        outcome = asked.outcome(
            BeliefStateToolFile.LIST_INDIVIDUALS,
            {BeliefStateInputKey.KIND: Container.__name__},
        )
        assert outcome == ToolOutcome(
            content={
                BeliefStateResultKey.INDIVIDUALS: asked.named(
                    [asked.scene.cup, asked.scene.bowl]
                )
            }
        )

    def test_a_kind_the_world_has_none_of_is_stated_as_unknown(self, asked):
        kind_name = "Teapot"
        outcome = asked.outcome(
            BeliefStateToolFile.LIST_INDIVIDUALS, {BeliefStateInputKey.KIND: kind_name}
        )
        assert outcome == ToolOutcome.from_exception(
            error=UnknownKind(kind_name=kind_name)
        )

    def test_an_individual_is_described_by_its_graded_facts(self, asked):
        cup = asked.scene.cup
        described = asked.belief_state.facts.describe(handle=asked.handle_of(cup))
        content = asked.outcome_about(
            BeliefStateToolFile.DESCRIBE_INDIVIDUAL, cup
        ).content
        assert content == {
            BeliefStateResultKey.HANDLE: described.handle,
            BeliefStateResultKey.KIND: PouringCup.__name__,
            BeliefStateResultKey.NAME: str(cup.name),
            BeliefStateResultKey.SHAPE_DIGEST: described.shape_digest,
            BeliefStateResultKey.POSE: described.pose.to_statement(),
            BeliefStateResultKey.EXTENT: described.extent.to_statement(),
            BeliefStateResultKey.MASS: described.mass.to_statement(),
            BeliefStateResultKey.MATERIAL: described.material.to_statement(),
            BeliefStateResultKey.FILL_SHARE: described.fill_share.to_statement(),
            BeliefStateResultKey.MISSING: [WorldFact.HELD_AT],
        }

    def test_the_mass_described_is_the_one_the_world_gives(self, asked):
        content = asked.outcome_about(
            BeliefStateToolFile.DESCRIBE_INDIVIDUAL, asked.scene.cup
        ).content
        mass = content[BeliefStateResultKey.MASS]
        assert mass[GradedValueKey.VALUE] == PouringSceneSetup().cup_mass
        assert mass[GradedValueKey.GRADE] is EvidenceGrade.OBSERVED


# %% handles a tool cannot answer about
class TestRefusedHandles:
    def test_a_handle_never_given_out_is_stated_with_how_to_get_one(self, asked):
        never_given = f"{PouringCup.__name__}#99"
        outcome = asked.outcome(
            BeliefStateToolFile.DESCRIBE_INDIVIDUAL,
            {BeliefStateInputKey.HANDLE: never_given},
        )
        assert outcome == ToolOutcome.from_exception(
            error=UnknownHandle(handle=never_given, kind_name=PouringCup.__name__)
        )

    def test_a_handle_of_another_kind_is_stated_with_the_kinds_asked_about(self, asked):
        cup = asked.scene.cup
        outcome = asked.outcome_about(
            BeliefStateToolFile.LIST_THINGS_HELD_BY_ROBOT, cup
        )
        assert outcome == ToolOutcome.from_exception(
            error=HandleNamesOtherKind(
                handle=asked.handle_of(cup),
                kind_name=PouringCup.__name__,
                accepted_kind_names=[AbstractRobot.__name__],
            )
        )

    def test_what_has_no_body_stands_in_no_relation_of_bodies(self, asked):
        joint = asked.belief_state.source.individuals_of(kind=DegreeOfFreedom)[0]
        outcome = asked.outcome_about(BeliefStateToolFile.LIST_SUPPORTING_BODIES, joint)
        assert outcome == ToolOutcome.from_exception(
            error=HandleNamesOtherKind(
                handle=asked.handle_of(joint),
                kind_name=DegreeOfFreedom.__name__,
                accepted_kind_names=[Body.__name__, HasRootBody.__name__],
            )
        )

    @pytest.mark.parametrize(
        ("tool_file", "object_name", "other_inputs", "fact"),
        [
            (BeliefStateToolFile.DERIVE_FILL_VOLUME, "bowl", {}, WorldFact.CONTENTS),
            (
                BeliefStateToolFile.DERIVE_MOUTH_HEIGHT_ABOVE_HAND,
                "cup",
                {},
                WorldFact.HELD_AT,
            ),
            (
                BeliefStateToolFile.DERIVE_FLOW_ONSET_TILT,
                "bowl",
                {BeliefStateInputKey.GRAVITY_AZIMUTH: 0.0},
                WorldFact.CONTENTS,
            ),
        ],
    )
    def test_a_quantity_resting_on_a_fact_not_known_is_stated_naming_the_fact(
        self,
        asked,
        tool_file: BeliefStateToolFile,
        object_name: str,
        other_inputs: dict,
        fact: WorldFact,
    ):
        handle = asked.handle_of(vars(asked.scene)[object_name])
        outcome = asked.outcome(
            tool_file, {BeliefStateInputKey.HANDLE: handle, **other_inputs}
        )
        assert outcome == ToolOutcome.from_exception(
            error=FactNotKnown(handle=handle, fact=fact)
        )

    def test_a_joint_has_no_shape_to_derive_a_capacity_from(self, asked):
        joint = asked.belief_state.source.individuals_of(kind=DegreeOfFreedom)[0]
        outcome = asked.outcome_about(
            BeliefStateToolFile.DERIVE_CONTAINER_CAPACITY, joint
        )
        assert outcome == ToolOutcome.from_exception(
            error=FactNotKnown(handle=asked.handle_of(joint), fact=WorldFact.SHAPE)
        )


# %% relations
class TestRelations:
    def test_the_things_resting_on_the_counter_are_the_four_objects(self, asked):
        outcome = asked.outcome_about(
            BeliefStateToolFile.LIST_THINGS_RESTING_ON, asked.scene.counter
        )
        assert outcome == ToolOutcome(
            content={BeliefStateResultKey.INDIVIDUALS: asked.named(asked.scene.objects)}
        )

    @pytest.mark.parametrize(
        ("tool_file", "related_to_cup"),
        [
            (
                BeliefStateToolFile.LIST_SUPPORTING_BODIES,
                lambda relations, cup: relations.supporting_bodies(body=cup.root),
            ),
            (
                BeliefStateToolFile.LIST_THINGS_RESTING_ON,
                lambda relations, cup: relations.things_resting_on(support=cup.root),
            ),
            (
                BeliefStateToolFile.LIST_ENCLOSING_BODIES,
                lambda relations, cup: relations.enclosing_bodies(body=cup.root),
            ),
            (
                BeliefStateToolFile.LIST_CONTAINED_THINGS,
                lambda relations, cup: relations.contained_things(container=cup.root),
            ),
        ],
    )
    def test_a_thing_is_asked_about_as_the_body_it_stands_on(
        self, asked, tool_file: BeliefStateToolFile, related_to_cup: Callable
    ):
        cup = asked.scene.cup
        related = related_to_cup(asked.belief_state.relations, cup)
        assert asked.outcome_about(tool_file, cup) == ToolOutcome(
            content={BeliefStateResultKey.INDIVIDUALS: asked.named(related)}
        )

    def test_a_body_is_told_by_the_name_the_world_gives_it(self, asked):
        content = asked.outcome_about(
            BeliefStateToolFile.LIST_SUPPORTING_BODIES, asked.scene.cup
        ).content
        names = [
            individual[BeliefStateResultKey.NAME]
            for individual in content[BeliefStateResultKey.INDIVIDUALS]
        ]
        assert str(asked.scene.counter.name) in names

    def test_the_counter_is_among_the_bodies_the_cup_rests_on(self, asked):
        content = asked.outcome_about(
            BeliefStateToolFile.LIST_SUPPORTING_BODIES, asked.scene.cup
        ).content
        (counter,) = asked.named([asked.scene.counter])
        assert counter in content[BeliefStateResultKey.INDIVIDUALS]

    @pytest.mark.parametrize(
        ("tool_file", "holder"),
        [
            (BeliefStateToolFile.LIST_THINGS_HELD_BY_ROBOT, lambda robot: robot),
            (
                BeliefStateToolFile.LIST_THINGS_HELD_BY_GRIPPER,
                lambda robot: robot.right_arm.end_effector,
            ),
        ],
    )
    def test_the_cup_taken_into_the_right_gripper_is_held(
        self, asked_with_held_cup, tool_file: BeliefStateToolFile, holder: Callable
    ):
        asked = asked_with_held_cup
        content = asked.outcome_about(tool_file, holder(asked.scene.robot)).content
        (cup,) = asked.named([asked.scene.cup])
        assert cup in content[BeliefStateResultKey.INDIVIDUALS]

    def test_the_robot_holds_nothing_while_the_cup_stands_on_the_counter(self, asked):
        outcome = asked.outcome_about(
            BeliefStateToolFile.LIST_THINGS_HELD_BY_ROBOT, asked.scene.robot
        )
        assert outcome == ToolOutcome(content={BeliefStateResultKey.INDIVIDUALS: []})

    def test_the_robot_holds_exactly_the_cup_taken_into_its_gripper(
        self, asked_with_held_cup
    ):
        asked = asked_with_held_cup
        outcome = asked.outcome_about(
            BeliefStateToolFile.LIST_THINGS_HELD_BY_ROBOT, asked.scene.robot
        )
        assert outcome == ToolOutcome(
            content={BeliefStateResultKey.INDIVIDUALS: asked.named([asked.scene.cup])}
        )

    def test_the_bowl_is_where_the_cup_can_be_poured_into(self, asked):
        outcome = asked.outcome_about(
            BeliefStateToolFile.LIST_POUR_DESTINATIONS, asked.scene.cup
        )
        assert outcome == ToolOutcome(
            content={BeliefStateResultKey.INDIVIDUALS: asked.named([asked.scene.bowl])}
        )


# %% grasps
class TestGrasps:
    def test_the_grasps_of_the_cup_are_those_it_offers_in_its_own_frame(self, asked):
        cup = asked.scene.cup
        outcome = asked.outcome_about(BeliefStateToolFile.LIST_GRASP_CANDIDATES, cup)
        assert outcome == ToolOutcome(
            content={
                BeliefStateResultKey.GRASPS: [
                    {
                        BeliefStateResultKey.HANDLE: asked.handle_of(candidate),
                        BeliefStateResultKey.GRASPABLE: asked.handle_of(
                            candidate.graspable
                        ),
                        BeliefStateResultKey.GRASP_POSE: GradedValue(
                            value=asked.belief_state.statement_form.state_value(
                                value=candidate.grasp_pose
                            ),
                            grade=EvidenceGrade.CONVENTIONAL,
                            setup=ValueSetup(
                                method=ListGraspCandidates.default_grasp_method
                            ),
                        ).to_statement(),
                    }
                    for candidate in asked.belief_state.grasps.grasps_of(graspable=cup)
                ]
            }
        )

    def test_a_grasp_keeps_its_handle_across_questions(self, asked):
        def grasp_handles() -> list[str]:
            outcome = asked.outcome_about(
                BeliefStateToolFile.LIST_GRASP_CANDIDATES, asked.scene.cup
            )
            return [
                grasp[BeliefStateResultKey.HANDLE]
                for grasp in outcome.content[BeliefStateResultKey.GRASPS]
            ]

        assert grasp_handles() == grasp_handles()

    def test_a_grasp_handle_names_the_grasp_it_was_given_to(self, asked):
        cup = asked.scene.cup
        outcome = asked.outcome_about(BeliefStateToolFile.LIST_GRASP_CANDIDATES, cup)
        named = [
            asked.belief_state.handles.individual_of(
                handle=grasp[BeliefStateResultKey.HANDLE]
            )
            for grasp in outcome.content[BeliefStateResultKey.GRASPS]
        ]
        assert all(
            named_grasp is offered
            for named_grasp, offered in zip(
                named, asked.belief_state.grasps.grasps_of(graspable=cup), strict=True
            )
        )

    def test_a_grasp_pose_names_the_frame_of_the_graspables_root_body(self, asked):
        cup = asked.scene.cup
        outcome = asked.outcome_about(BeliefStateToolFile.LIST_GRASP_CANDIDATES, cup)
        frames = {
            grasp[BeliefStateResultKey.GRASP_POSE][GradedValueKey.VALUE][PoseKey.FRAME]
            for grasp in outcome.content[BeliefStateResultKey.GRASPS]
        }
        assert frames == {asked.handle_of(cup.root)}

    def test_what_cannot_be_grasped_is_refused(self, asked):
        counter = asked.scene.counter
        outcome = asked.outcome_about(
            BeliefStateToolFile.LIST_GRASP_CANDIDATES, counter
        )
        assert outcome == ToolOutcome.from_exception(
            error=HandleNamesOtherKind(
                handle=asked.handle_of(counter),
                kind_name=type(counter).__name__,
                accepted_kind_names=[IsGraspable.__name__],
            )
        )


# %% derived quantities
class TestDerivedQuantities:
    @pytest.mark.parametrize(
        ("tool_file", "derived_of_cup"),
        [
            (
                BeliefStateToolFile.DERIVE_CONTAINER_CAPACITY,
                lambda derived, cup: derived.container_capacity(handle=cup),
            ),
            (
                BeliefStateToolFile.DERIVE_FILL_VOLUME,
                lambda derived, cup: derived.fill_volume(handle=cup),
            ),
            (
                BeliefStateToolFile.DERIVE_CONTAINER_HEIGHT,
                lambda derived, cup: derived.container_height(handle=cup),
            ),
        ],
    )
    def test_a_quantity_of_the_cup_is_stated_with_its_grade_unit_and_method(
        self, asked, tool_file: BeliefStateToolFile, derived_of_cup: Callable
    ):
        cup = asked.scene.cup
        quantity: GradedValue = derived_of_cup(
            asked.belief_state.derived, asked.handle_of(cup)
        )
        assert asked.outcome_about(tool_file, cup) == ToolOutcome(
            content=quantity.to_statement()
        )

    def test_the_reach_distance_is_measured_from_the_agent_named(self, asked):
        handles = {
            BeliefStateInputKey.HANDLE: asked.handle_of(asked.scene.cup),
            BeliefStateInputKey.AGENT_HANDLE: asked.handle_of(asked.scene.robot),
        }
        distance = asked.belief_state.derived.reach_distance(
            handle=handles[BeliefStateInputKey.HANDLE],
            agent_handle=handles[BeliefStateInputKey.AGENT_HANDLE],
        )
        outcome = asked.outcome(BeliefStateToolFile.DERIVE_REACH_DISTANCE, handles)
        assert outcome == ToolOutcome(content=distance.to_statement())

    def test_the_mouth_height_of_a_held_cup_is_stated(self, asked_with_held_cup):
        asked = asked_with_held_cup
        cup = asked.scene.cup
        mouth_height = asked.belief_state.derived.mouth_height_above_hand(
            handle=asked.handle_of(cup)
        )
        outcome = asked.outcome_about(
            BeliefStateToolFile.DERIVE_MOUTH_HEIGHT_ABOVE_HAND, cup
        )
        assert outcome == ToolOutcome(content=mouth_height.to_statement())

    def test_the_tilt_a_half_full_cup_lets_its_contents_out_at_is_stated(self, asked):
        azimuth = 0.0
        handle = asked.handle_of(asked.scene.cup)
        onset = asked.belief_state.derived.flow_onset_tilt(
            handle=handle, gravity_azimuth=azimuth
        )
        outcome = asked.outcome(
            BeliefStateToolFile.DERIVE_FLOW_ONSET_TILT,
            {
                BeliefStateInputKey.HANDLE: handle,
                BeliefStateInputKey.GRAVITY_AZIMUTH: azimuth,
            },
        )
        assert outcome == ToolOutcome(content=onset.to_statement())

    def test_an_empty_cup_is_stated_to_let_nothing_out(self, pouring_scene):
        asked = AskedBeliefState.from_scene(pouring_scene, fill_share=0.0)
        outcome = asked.outcome(
            BeliefStateToolFile.DERIVE_FLOW_ONSET_TILT,
            {
                BeliefStateInputKey.HANDLE: asked.handle_of(asked.scene.cup),
                BeliefStateInputKey.GRAVITY_AZIMUTH: 0.0,
            },
        )
        assert outcome.content[GradedValueKey.VALUE] is None
        assert not outcome.is_error


# %% asked by an agent
def test_an_agent_grounds_its_answer_in_what_the_tools_return(asked):
    cup_handle = asked.handle_of(asked.scene.cup)
    height = asked.belief_state.derived.container_height(handle=cup_handle)
    agent = Agent(
        role="You answer about the world as the robot believes it now.",
        tools=asked.toolbox.tools,
        client=ScriptedToolClient(
            turns=[
                ModelTurn(
                    tool_requests=[
                        asked.request(
                            BeliefStateToolFile.LIST_INDIVIDUALS,
                            {BeliefStateInputKey.KIND: PouringCup.__name__},
                        )
                    ]
                ),
                ModelTurn(
                    tool_requests=[
                        asked.request(
                            BeliefStateToolFile.DERIVE_CONTAINER_HEIGHT,
                            {BeliefStateInputKey.HANDLE: cup_handle},
                        )
                    ]
                ),
                answering(finding(cup_handle, call=1), finding(height.value, call=2)),
            ]
        ),
    )
    answer = agent.ask(question="Which cup is there, and how high is it?")
    assert [(found.value, found.grade) for found in answer.findings] == [
        (cup_handle, None),
        (height.value, EvidenceGrade.DERIVED),
    ]
