"""
The kinds of thing the belief state says its world holds, read from the apartment with
tableware.
"""

from __future__ import annotations

import pytest
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import (
    HasHandle,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cutlery,
    DiningTable,
    Fork,
    Knife,
    Plate,
    PouringCup,
    Spoon,
    Table,
)

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithTableware,
    Pr2InApartmentWithTableware,
)
from llm_reasoner.world_source.seat import Seat


# %% fixtures
@pytest.fixture(scope="module")
def source() -> ApartmentWithTableware:
    """
    :return: The source of the apartment with tableware, with its defaults.
    """
    return ApartmentWithTableware()


@pytest.fixture(scope="module")
def kinds(source: ApartmentWithTableware) -> dict[str, int]:
    """
    :return: The kinds of thing the belief state of the PR2 in that apartment holds.
    """
    return BeliefState(
        world=Pr2InApartmentWithTableware(apartment=source).create_world()
    ).kinds_of_things()


# %% the kinds
def test_a_kind_is_counted_by_the_things_the_world_holds_of_it(
    kinds: dict[str, int], source: ApartmentWithTableware
) -> None:
    assert {
        kind.__name__: kinds[kind.__name__]
        for kind in (Plate, Fork, Knife, Spoon, PouringCup, Bowl, DiningTable, Seat)
    } == {
        Plate.__name__: len(source.plates),
        Fork.__name__: len(source.forks),
        Knife.__name__: len(source.knives),
        Spoon.__name__: len(source.spoons) + 1,
        PouringCup.__name__: len(source.cups) + 1,
        Bowl.__name__: len(source.bowls) + 1,
        DiningTable.__name__: 1,
        Seat.__name__: len(source.seats),
    }


def test_a_thing_is_counted_under_its_own_kind_and_not_under_a_more_general_one(
    kinds: dict[str, int],
) -> None:
    assert not {Cutlery.__name__, Table.__name__} & kinds.keys()


def test_what_only_groups_things_by_a_trait_is_no_kind_of_thing(
    kinds: dict[str, int],
) -> None:
    assert not {HasHandle.__name__, HasRootBody.__name__} & kinds.keys()


def test_a_robot_and_its_parts_are_no_things_of_the_home(kinds: dict[str, int]) -> None:
    assert not {kind.__name__ for kind in (AbstractRobot, Arm)} & kinds.keys()
