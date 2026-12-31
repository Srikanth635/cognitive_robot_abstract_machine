"""Asking the frames with KRROOD alone: the verbs as its predicates, and what it says of them in English."""

import pytest
from krrood.entity_query_language.factories import entity, not_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.frames import (
    BelongsIn,
    CallsFor,
    Causes,
    CouldBeUsedIn,
    CouldGoIn,
    Enables,
    Frames,
    Involves,
    IsA,
    IsUsedIn,
    KnownThing,
    Precedes,
    Requires,
)


@pytest.fixture(scope="module")
def frames():
    return Frames()


def names(query):
    return {str(getattr(found, "name", found)) for found in query.tolist()}


def test_a_variable_is_written_as_everywhere_in_krrood(frames):
    thing = variable(KnownThing, frames.stored)
    light = names(entity(thing).where(thing.is_a("Vessel"), thing.weight < 0.1))
    assert "PaperCup" in light and "Pot" not in light


def test_a_name_that_is_none_is_refused(frames):
    with pytest.raises(TypeError, match="has to be one as well"):
        frames.frame(3)


def test_every_verb_is_a_predicate_of_krrood_as_well(frames):
    """Both forms find the same, and with a predicate a variable may stand on either side alone."""
    action, thing, place, state = frames.actions(), frames.things(), frames.things(), frames.states()
    plate, pouring = frames.frame("Plate"), frames.frame("Pouring")
    for method, predicate in (
        (action.involves("Sponge", role="tool"), Involves(whole=action, part="Sponge", role="tool")),
        (action.is_a("Placing"), IsA(frame=action, kind="Placing")),
        (action.requires("held", of="Cup"), Requires(frame=action, state="held", of="Cup")),
        (action.causes("clean", False), Causes(frame=action, state="clean", value=False)),
        (action.enables("Pouring"), Enables(first=action, then=pouring)),
        (action.calls_for("PickingUp"), CallsFor(frame=action, other="PickingUp")),
        (action.precedes("Pouring"), Precedes(first=action, then="Pouring")),
    ):
        assert names(entity(action).where(method)) == names(entity(action).where(predicate))
    for method, predicate in (
        (thing.belongs_in("Fridge"), BelongsIn(thing=thing, place="Fridge")),
        (thing.could_go_in("Shelf"), CouldGoIn(thing=thing, place="Shelf")),
        (thing.is_used_in("Brewing"), IsUsedIn(thing=thing, action="Brewing")),
        (thing.could_be_used_in("Pouring"), CouldBeUsedIn(thing=thing, action="Pouring")),
    ):
        assert names(entity(thing).where(method)) == names(entity(thing).where(predicate)) != set()
    assert "Shelf" in names(entity(place).where(BelongsIn(thing=plate, place=place)))
    assert "held == True" in names(entity(state).where(Requires(frame=pouring, state=state)))


def test_krrood_says_a_query_in_english(frames):
    action, other, thing = frames.actions(), frames.actions(), frames.things()
    for query, said in (
        (entity(action).where(Causes(frame=action, state="clean")), "causes 'clean'"),
        (entity(action).where(Causes(frame=action, state="open", value=False)), "causes 'open' to be False"),
        (
            entity(action).where(not_(Requires(frame=action, state="held", of="Cup"))),
            "does not require 'held' for 'Cup'",
        ),
        (entity(thing).where(CouldGoIn(thing=thing, place="Shelf")), "is able to go in 'Shelf'"),
        (entity(thing).where(IsUsedIn(thing=thing, action="Brewing")), "is used in 'Brewing'"),
        (entity(thing).where(IsA(frame=thing, kind="Vessel")), "is a kind of 'Vessel'"),
        (entity(action).where(Involves(whole=action, part="Sponge", role="tool")), "involves 'Sponge' as its tool"),
        (set_of(action, other).where(Enables(first=action, then=other)), "enables the other KnownAction"),
    ):
        assert said in verbalize_expression(query)
