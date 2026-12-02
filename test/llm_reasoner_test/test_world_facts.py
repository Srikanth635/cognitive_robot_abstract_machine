"""
Tests of the facts asked about the individuals of a world: what the world model gives,
what the scene states, and how each value is graded.
"""

from __future__ import annotations

import gc
import math
from dataclasses import asdict

import pytest

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import (
    GradedValue,
    GradedValueKey,
    ValueSetup,
)
from llm_reasoner.evidence.units import Unit
from llm_reasoner.world.exceptions import (
    ContentsStatedTwice,
    ExpiredHandle,
    FactNotKnown,
    FillShareOutOfRange,
    UnknownHandle,
)
from llm_reasoner.world.facts import Rotation, WorldFact, WorldFacts
from llm_reasoner.world.naming import HandleRegistry
from llm_reasoner.world.statements import ContainedMaterial, SceneStatements

from .resolver_mimics import CandidateBody
from .world_fact_mimics import FactsGivenPerBody, pose_on_table, single_triangle


# %% fixtures
@pytest.fixture
def cup() -> CandidateBody:
    """
    :return: A body the world model and the scene know everything about.
    """
    return CandidateBody(name="cup")


@pytest.fixture
def stone() -> CandidateBody:
    """
    :return: A body the world model and the scene know nothing about.
    """
    return CandidateBody(name="stone")


@pytest.fixture
def cup_mass() -> float:
    return 0.25


@pytest.fixture
def water_in_cup(cup: CandidateBody) -> ContainedMaterial:
    """
    :return: The statement that the cup is half full of water.
    """
    return ContainedMaterial(about=cup, material="water", fill_share=0.5)


@pytest.fixture
def facts(
    cup: CandidateBody, cup_mass: float, water_in_cup: ContainedMaterial
) -> WorldFacts:
    """
    :return: The facts of a world whose model gives every fact of the cup.
    """
    return WorldFacts(
        handles=HandleRegistry(),
        physical=FactsGivenPerBody(
            shapes={cup: single_triangle()},
            poses={cup: pose_on_table()},
            masses={cup: cup_mass},
        ),
        statements=SceneStatements(contents=[water_in_cup]),
    )


# %% evidence grades
def test_the_grades_are_ranked_the_best_backed_first():
    assert [grade.rank for grade in EvidenceGrade] == list(range(len(EvidenceGrade)))
    assert EvidenceGrade.OBSERVED.rank < EvidenceGrade.STATED.rank


def test_a_conventional_value_is_backed_only_better_than_a_generated_one():
    assert EvidenceGrade.CONVENTIONAL.rank == EvidenceGrade.GENERATED.rank - 1


# %% facts the world model gives
class TestPhysicalFacts:
    def test_the_shape_is_the_one_the_world_model_gives(self, facts, cup):
        handle = facts.handles.handle_of(individual=cup)
        assert facts.shape(handle=handle) == single_triangle()

    def test_the_pose_is_the_one_the_world_model_gives(self, facts, cup):
        handle = facts.handles.handle_of(individual=cup)
        assert facts.pose(handle=handle) == pose_on_table()

    def test_the_mass_is_the_one_the_world_model_gives(self, facts, cup, cup_mass):
        handle = facts.handles.handle_of(individual=cup)
        assert facts.mass(handle=handle) == cup_mass

    @pytest.mark.parametrize(
        "fact", [WorldFact.SHAPE, WorldFact.POSE, WorldFact.MASS], ids=str
    )
    def test_a_fact_the_world_model_lacks_is_refused_naming_it(
        self, facts, stone, fact: WorldFact
    ):
        handle = facts.handles.handle_of(individual=stone)
        asking = {
            WorldFact.SHAPE: facts.shape,
            WorldFact.POSE: facts.pose,
            WorldFact.MASS: facts.mass,
        }[fact]
        with pytest.raises(FactNotKnown) as raised:
            asking(handle=handle)
        assert (raised.value.handle, raised.value.fact) == (handle, fact)

    def test_where_a_held_individual_is_held_is_the_hands_pose(self, cup):
        facts = WorldFacts(
            handles=HandleRegistry(),
            physical=FactsGivenPerBody(hands={cup: pose_on_table()}),
        )
        handle = facts.handles.handle_of(individual=cup)
        assert facts.held_at(handle=handle) == pose_on_table()

    def test_an_individual_nothing_holds_is_held_nowhere(self, facts, cup):
        handle = facts.handles.handle_of(individual=cup)
        with pytest.raises(FactNotKnown) as raised:
            facts.held_at(handle=handle)
        assert (raised.value.handle, raised.value.fact) == (handle, WorldFact.HELD_AT)

    def test_a_handle_never_given_out_is_refused(self, facts):
        with pytest.raises(UnknownHandle):
            facts.mass(handle="a handle never given out")

    def test_a_handle_of_a_removed_individual_is_refused(self, facts):
        removed = CandidateBody(name="gone")
        handle = facts.handles.handle_of(individual=removed)
        del removed
        gc.collect()
        with pytest.raises(ExpiredHandle):
            facts.mass(handle=handle)


# %% the facts of an individual, graded
class TestGradedFacts:
    def test_what_the_world_model_holds_is_graded_observed_with_its_method(
        self, facts, cup, cup_mass
    ):
        described = facts.describe(handle=facts.handles.handle_of(individual=cup))
        methods = facts.physical.methods
        assert described.mass == GradedValue(
            value=cup_mass,
            grade=EvidenceGrade.OBSERVED,
            setup=ValueSetup(method=methods.mass),
        )
        assert described.pose == GradedValue(
            value=pose_on_table(),
            grade=EvidenceGrade.OBSERVED,
            setup=ValueSetup(method=methods.pose),
        )

    def test_the_extent_is_read_off_the_shape_and_names_it_as_its_source(
        self, facts, cup
    ):
        described = facts.describe(handle=facts.handles.handle_of(individual=cup))
        shape = single_triangle()
        assert described.extent == GradedValue(
            value=shape.extent,
            grade=EvidenceGrade.OBSERVED,
            setup=ValueSetup(
                method=facts.physical.methods.extent, sources=(shape.digest_iri,)
            ),
        )
        assert described.shape_digest == shape.digest

    def test_what_the_scene_states_is_graded_stated(self, facts, cup, water_in_cup):
        described = facts.describe(handle=facts.handles.handle_of(individual=cup))
        stated = ValueSetup(method=SceneStatements.contents_method)
        assert described.material == GradedValue(
            value=water_in_cup.material, grade=EvidenceGrade.STATED, setup=stated
        )
        assert described.fill_share == GradedValue(
            value=water_in_cup.fill_share, grade=EvidenceGrade.STATED, setup=stated
        )

    def test_the_facts_not_given_are_named_missing(self, facts, cup, stone):
        known = facts.describe(handle=facts.handles.handle_of(individual=cup))
        unknown = facts.describe(handle=facts.handles.handle_of(individual=stone))
        assert known.missing == [WorldFact.HELD_AT]
        assert unknown.missing == list(WorldFact)
        assert unknown.kind_name == CandidateBody.__name__

    def test_the_facts_not_known_among_those_asked_are_named(self, facts, cup, stone):
        asked = [WorldFact.MASS, WorldFact.HELD_AT]
        cup_handle = facts.handles.handle_of(individual=cup)
        stone_handle = facts.handles.handle_of(individual=stone)
        assert facts.unknown_facts(handle=cup_handle, facts=asked) == [
            WorldFact.HELD_AT
        ]
        assert facts.unknown_facts(handle=stone_handle, facts=asked) == asked


# %% graded values as a tool states them
class TestGradedValueStatements:
    def test_a_quantity_is_stated_with_its_grade_unit_method_and_sources(self):
        setup = ValueSetup(method="weighed on a scale", sources=("urn:scale:1",))
        mass = GradedValue(
            value=0.25, grade=EvidenceGrade.MEASURED, setup=setup, unit=Unit.KILOGRAM
        )
        assert mass.to_statement() == {
            GradedValueKey.VALUE: mass.value,
            GradedValueKey.GRADE: mass.grade,
            GradedValueKey.METHOD: setup.method,
            GradedValueKey.SOURCES: list(setup.sources),
            GradedValueKey.UNIT: mass.unit,
        }

    def test_a_value_without_a_unit_is_stated_without_one(self):
        material = GradedValue(
            value="water", grade=EvidenceGrade.STATED, setup=ValueSetup(method="said")
        )
        assert GradedValueKey.UNIT not in material.to_statement()

    def test_a_value_with_parts_is_stated_part_by_part(self):
        pose = GradedValue(
            value=pose_on_table(),
            grade=EvidenceGrade.OBSERVED,
            setup=ValueSetup(method="seen"),
        )
        assert pose.to_statement()[GradedValueKey.VALUE] == asdict(pose_on_table())


# %% values of facts
class TestFactValues:
    def test_the_extent_of_a_shape_is_its_reach_along_each_axis(self):
        extent = single_triangle().extent
        assert (extent.along_x, extent.along_y, extent.along_z) == (0.2, 0.1, 0.0)

    def test_the_same_surface_has_the_same_digest(self):
        assert single_triangle().digest == single_triangle().digest

    def test_an_upright_rotation_is_not_tilted(self):
        assert pose_on_table().rotation.measure_tilt() == 0.0

    def test_a_rotation_laid_on_its_side_is_tilted_a_quarter_turn(self):
        on_its_side = Rotation(
            x=math.sin(math.pi / 4), y=0.0, z=0.0, w=math.cos(math.pi / 4)
        )
        assert on_its_side.measure_tilt() == pytest.approx(math.pi / 2)


# %% what the scene states
class TestSceneStatements:
    def test_the_contents_are_the_ones_the_scene_states(self, facts, cup, water_in_cup):
        handle = facts.handles.handle_of(individual=cup)
        assert facts.contents(handle=handle) is water_in_cup

    def test_contents_the_scene_does_not_state_are_refused_naming_them(
        self, facts, stone
    ):
        handle = facts.handles.handle_of(individual=stone)
        with pytest.raises(FactNotKnown) as raised:
            facts.contents(handle=handle)
        assert (raised.value.handle, raised.value.fact) == (handle, WorldFact.CONTENTS)

    @pytest.mark.parametrize("fill_share", [-0.1, 1.1])
    def test_a_fill_share_outside_the_capacity_is_refused(self, cup, fill_share):
        with pytest.raises(FillShareOutOfRange) as raised:
            ContainedMaterial(about=cup, material="water", fill_share=fill_share)
        assert raised.value.fill_share == fill_share

    @pytest.mark.parametrize("fill_share", [0.0, 1.0])
    def test_an_empty_or_full_container_can_be_stated(self, cup, fill_share):
        statement = ContainedMaterial(
            about=cup, material="water", fill_share=fill_share
        )
        assert statement.fill_share == fill_share

    def test_contents_stated_twice_for_one_container_are_refused(
        self, cup, water_in_cup
    ):
        oil = ContainedMaterial(about=cup, material="olive oil", fill_share=0.2)
        with pytest.raises(ContentsStatedTwice) as raised:
            SceneStatements(contents=[water_in_cup, oil])
        assert raised.value.statements == [water_in_cup, oil]
