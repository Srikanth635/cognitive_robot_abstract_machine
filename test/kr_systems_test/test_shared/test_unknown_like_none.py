"""What is not known behaves in a query as ``None`` does in CRAM: every query is asked of both, and has to end the same way."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
from krrood.entity_query_language.factories import (
    average,
    entity,
    max,
    min,
    not_,
    sum,
    variable,
)
from typing_extensions import Any

from kr_systems import DOES_NOT_APPLY, NOT_KNOWN, NotKnown, UnknownHasNoOrder

# %% two heavy things and one that nobody has weighed


@dataclass(eq=False, kw_only=True)
class Weighed:
    """Something that may have been weighed."""

    name: str
    """What it is called."""

    weight: float | NotKnown | None
    """What it weighs, if that is known."""


def _weighed(*, unknown: NotKnown | None) -> Any:
    """
    :param unknown: What stands for a weight that nobody knows.
    :return: A variable over things, of which the second has such a weight.
    """
    weights = {"pot": 3.0, "samovar": unknown, "cup": 1.0}
    return variable(
        Weighed, [Weighed(name=name, weight=weight) for name, weight in weights.items()]
    )


# %% what finds it, and what does not


@pytest.mark.parametrize("unknown", [None, NOT_KNOWN, DOES_NOT_APPLY])
@pytest.mark.parametrize(
    ("condition", "found"),
    [
        (lambda weight: weight == 3.0, ["pot"]),
        (lambda weight: weight != 3.0, ["samovar", "cup"]),
        (lambda weight: not_(weight == 3.0), ["samovar", "cup"]),
        (lambda weight: weight == None, ["samovar"]),  # noqa: E711
        (lambda weight: weight != None, ["pot", "cup"]),  # noqa: E711
    ],
)
def test_it_is_equal_to_none_and_different_from_every_value(
    unknown: NotKnown | None, condition: Callable[[Any], Any], found: list[str]
) -> None:
    thing = _weighed(unknown=unknown)
    assert [
        each.name for each in entity(thing).where(condition(thing.weight)).tolist()
    ] == found


def test_two_unknown_values_are_equal() -> None:
    assert NOT_KNOWN == DOES_NOT_APPLY and not NOT_KNOWN != DOES_NOT_APPLY


# %% what needs an order


@pytest.mark.parametrize("unknown", [None, NOT_KNOWN, DOES_NOT_APPLY])
@pytest.mark.parametrize(
    "query",
    [
        lambda thing: entity(thing).where(thing.weight < 2),
        lambda thing: entity(thing).where(thing.weight >= 2),
        lambda thing: entity(thing).where(not_(thing.weight < 2)),
        lambda thing: entity(thing).ordered_by(variable=thing.weight),
        lambda thing: max(entity(thing.weight)),
        lambda thing: min(entity(thing.weight)),
        lambda thing: sum(entity(thing.weight)),
        lambda thing: average(entity(thing.weight)),
    ],
)
def test_what_needs_an_order_is_an_error(
    unknown: NotKnown | None, query: Callable[[Any], Any]
) -> None:
    with pytest.raises(TypeError):
        query(_weighed(unknown=unknown)).tolist()


@pytest.mark.parametrize("unknown", [None, NOT_KNOWN, DOES_NOT_APPLY])
def test_asking_for_what_is_known_first_leaves_it_out(unknown: NotKnown | None) -> None:
    thing = _weighed(unknown=unknown)
    light = entity(thing).where(thing.weight != None, thing.weight < 2)  # noqa: E711
    assert [each.name for each in light.tolist()] == ["cup"]


@pytest.mark.parametrize("unknown", [None, NOT_KNOWN, DOES_NOT_APPLY])
def test_what_is_known_can_be_sorted(unknown: NotKnown | None) -> None:
    thing = _weighed(unknown=unknown)
    by_weight = (
        entity(thing).where(thing.weight != None).ordered_by(variable=thing.weight)
    )  # noqa: E711
    assert [each.name for each in by_weight.tolist()] == ["cup", "pot"]


def test_a_number_on_the_other_side_makes_no_difference() -> None:
    with pytest.raises(UnknownHasNoOrder):
        _ = NOT_KNOWN < 2
    with pytest.raises(UnknownHasNoOrder):
        _ = 2 < NOT_KNOWN
