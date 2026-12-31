"""The events that the system comes with, and what follows from them."""

import pytest
from krrood.entity_query_language.factories import entity, not_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_systems.image_schemas import (
    RELATIONS,
    BeginsIn,
    Compulsion,
    Contact,
    Containment,
    Covering,
    EndsIn,
    Event,
    GoesInto,
    GoesOutOf,
    HoldsIn,
    ImageSchema,
    ImageSchemaError,
    ImageSchemas,
    IsFalling,
    IsHypothesis,
    IsImplied,
    Law,
    Link,
    NoSuchEvent,
    PartWhole,
    Requires,
    ResemblesEvent,
    Scene,
    SourcePathGoal,
    Standing,
    Statement,
    Support,
    TakesPartIn,
    Tilted,
    Way,
    compare,
    counterparts,
    scenes_like_now,
)

FETCHING = "take the milk out of the closed fridge and put it on the table"
POURING = "pour milk from a carton into a mug"
DROPPING = "drop an egg on the floor"
POSTING = "put a letter into an envelope"


@pytest.fixture
def system():
    return ImageSchemas()


def test_an_event_takes_the_things_that_the_caller_has(system):
    mug = object()
    pouring = system.imagine(POURING, mug=mug)
    into = variable(Containment, pouring.schemas)
    assert [each.contained for each in entity(into).where(into.container == mug).tolist()] == ["milk"]


def test_a_participant_that_does_not_take_part_is_refused(system):
    with pytest.raises(ImageSchemaError, match="Nobody called spoon"):
        system.imagine(POURING, spoon=object())


def test_an_unknown_event_says_so_and_asks_nobody(system):
    with pytest.raises(NoSuchEvent, match="asking"):
        system.imagine("fold a napkin")


def test_a_schema_that_lasts_is_one_object(system):
    pouring = system.imagine(POURING)
    [on_the_table] = [each for each in pouring.schemas if isinstance(each, Support) and each.named == ("mug", "table")]
    assert all(on_the_table in scene.schemas for scene in pouring.scenes)
    assert (on_the_table.begins, on_the_table.ends) == (0, None)


def test_what_supports_or_links_also_touches(system):
    touching = variable(Contact, system.imagine(POURING).schemas)
    assert {type(each) for each in entity(touching).tolist()} == {Support, Link}


def test_milk_in_a_carton_in_a_fridge_is_in_the_fridge_until_the_carton_is_out(system):
    fetching = system.imagine(FETCHING)
    inside = variable(Containment, fetching.schemas)
    [follows] = entity(inside).where(IsImplied(schema=inside)).tolist()
    assert follows.named == ("milk", "fridge") and follows.said_by == fetching.said_by
    [carton] = [each for each in fetching.schemas if isinstance(each, Containment) and each.named == ("carton", "fridge")]
    assert follows.ends == carton.ends is not None


def test_what_has_to_be_so_before_the_carton_comes_out(system):
    """The example of Hedblom et al. 2021: it needs the open fridge, and that needs the door to be moved."""
    schemas = system.imagine(FETCHING).schemas
    out, needed = variable(SourcePathGoal, schemas), variable(ImageSchema, schemas)
    query = entity(needed).where(GoesOutOf(movement=out, container="fridge"), out.mover == "carton", Requires(schema=out, needed=needed))
    found = query.tolist()
    assert {"Opening(fridge)", "Link(carton, hand)"} <= {str(each) for each in found}
    [opening] = [each for each in found if str(each) == "Opening(fridge)"]
    assert "door" in {each.mover for each in opening.requires}


def test_milk_falls_into_the_mug_and_the_carton_does_not(system):
    movement = variable(SourcePathGoal, system.imagine(POURING).schemas)
    [milk] = entity(movement).where(IsFalling(movement=movement), GoesInto(movement=movement, container="mug")).tolist()
    assert milk.mover == "milk" and milk.out_of == ["carton"]
    assert {"Opening(mug)", "Opening(carton)", "Above(carton, mug)", "Tilted(carton)"} == {str(each) for each in milk.requires}


def test_contents_go_along(system):
    movement = variable(SourcePathGoal, system.imagine(DROPPING).schemas)
    assert {each.mover for each in entity(movement).where(IsImplied(schema=movement)).tolist()} == {"insides"}


def test_nothing_is_a_condition_of_itself(system):
    def conditions(schema, seen=()):
        assert schema not in seen
        for each in schema.requires:
            assert schema in each.enables
            conditions(each, (*seen, schema))

    for event in system.events:
        for each in event.schemas:
            conditions(each)


def test_scenes_are_asked_for_by_what_begins_and_ends(system):
    pouring = system.imagine(POURING)
    scene, schema = variable(Scene, pouring.scenes), variable(Containment, pouring.schemas)
    changes = set_of(schema, scene)
    begun = changes.where(BeginsIn(schema=schema, scene=scene)).tolist()
    ended = set_of(schema, scene).where(EndsIn(schema=schema, scene=scene)).tolist()
    assert [str(each[schema]) for each in begun] == ["Containment(milk, mug)"]
    assert [str(each[schema]) for each in ended] == ["Containment(milk, carton)"]
    assert begun[0][scene] is ended[0][scene]
    assert set_of(schema, scene).where(not_(HoldsIn(schema=schema, scene=scene))).tolist()


def test_events_with_the_same_change_resemble_each_other(system):
    one, other = variable(Event, system.events), variable(Event, system.events)
    pairs = set_of(one, other).where(ResemblesEvent(event=one, other=other), one.name != other.name).tolist()
    assert (POURING, "pour water from a kettle into a teapot") in {(each[one].name, each[other].name) for each in pairs}
    assert counterparts(system.imagine(POSTING), system.imagine("put an apple into a bowl"))["envelope"] == "bowl"
    posting, pouring = system.imagine(POSTING), system.imagine(POURING)
    assert counterparts(posting, posting) == {each: each for each in ("letter", "table", "envelope")}
    assert counterparts(posting, pouring) is None  # a letter leaves a surface, and milk leaves a container


def test_everything_is_a_hypothesis_but_the_laws(system):
    said = variable(Statement, system.stored)
    assert {type(each) for each in entity(said).where(not_(IsHypothesis(statement=said))).tolist()} == {Law}
    assert all(each.source for each in (*system.laws, *RELATIONS.values()))


def test_what_is_seen_tells_the_scene_and_stays_as_evidence(system):
    pouring = system.imagine(POURING)
    true = {("Support", "mug", "table"), ("Support", "carton", "table")}

    def looks(schema):
        return (type(schema).__name__, *schema.named) in true if isinstance(schema, Support) else None

    assert [each.number for each in scenes_like_now(pouring, looks)] == [0, 1, 8, 9]
    true.remove(("Support", "mug", "table"))
    assert scenes_like_now(pouring, looks) == []
    [wrong] = compare(pouring.scenes[0], looks, source="a test")
    assert wrong.named == ("mug", "table") and wrong.standing is Standing.DISAGREED and wrong.is_hypothesis


def test_the_predicates_can_be_said_in_english(system):
    schemas = system.imagine(POURING).schemas
    schema, needed = variable(ImageSchema, schemas), variable(ImageSchema, schemas)
    said = verbalize_expression(entity(schema).where(Requires(schema=schema, needed=needed), TakesPartIn(thing="mug", schema=schema)))
    assert "requires" in said and "takes part in" in said


# What the audit of December 2026 added ---------------------------------------------------------------


def test_to_lift_something_changes_what_supports_it(system):
    picking_up = system.imagine("PickingUp")
    [lost], [gained] = ([each for each in some if isinstance(each, Support)] for some in (picking_up.lost, picking_up.gained))
    assert (str(lost), str(gained)) == ("Support(object, support)", "Support(object, hand)")
    assert gained.follows_from is not None and "Link(object, hand)" in {str(each) for each in gained.requires}


def test_pushing_moves_a_thing_and_leaves_no_relation_behind(system):
    pushing = system.imagine("push a mug aside on the counter")
    [push] = [each for each in pushing.schemas if isinstance(each, Compulsion)]
    movement = variable(SourcePathGoal, pushing.schemas)
    assert "mug" in {each.mover for each in entity(movement).where(Requires(schema=movement, needed=push)).tolist()}
    assert pushing.lost == pushing.gained == []


def test_a_slice_is_cut_off_and_falls(system):
    cutting = system.imagine("cut a slice of bread off a loaf with a knife")
    [part] = [each for each in cutting.lost if isinstance(each, PartWhole)]
    assert part.part == "slice" and any(each.falls and each.mover == "slice" for each in cutting.schemas if isinstance(each, SourcePathGoal))


def test_a_lid_covers_the_opening(system):
    lid = system.imagine("put a lid on a pot")
    [cover] = [each for each in lid.gained if isinstance(each, Covering)]
    assert [str(each) for each in lid.lost if str(each).startswith("Opening")] == ["Opening(pot)"] and cover.covered == "pot"


def test_stirring_goes_over_and_over_and_milk_needs_a_tilted_carton(system):
    assert Way.LOOP in {each.way for each in system.imagine("stir soup in a pot with a spoon").schemas if isinstance(each, SourcePathGoal)}
    [milk] = [each for each in system.imagine(POURING).schemas if isinstance(each, SourcePathGoal) and each.falls]
    assert any(isinstance(each, Tilted) for each in milk.requires)
