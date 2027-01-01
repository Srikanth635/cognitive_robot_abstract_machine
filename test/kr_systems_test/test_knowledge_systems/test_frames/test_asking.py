"""Asking the frames in one's own words: single frames, all of them in EQL, a room, and one answer."""

import pathlib
import runpy

import pytest
from krrood.entity_query_language.factories import (
    contains,
    entity,
    not_,
    or_,
    set_of,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import HasType
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Mug,
    Table,
)
from .small_worlds import world_with

from kr_systems import UnknownHasNoOrder
from kr_systems.knowledge_systems.frames import (
    FrameGenerator,
    KnowledgeBase,
    LanguageModel,
    ModelDescriber,
    household,
)
from kr_systems.knowledge_systems.frames.asking.known import (
    NOT_KNOWN,
    KnownAction,
    KnownFrame,
    KnownMovement,
    NoSuchName,
)
from kr_systems.knowledge_systems.frames.frame_classes.expressions import Comparison, Sign, SlotOf
from kr_systems.knowledge_systems.frames.frame_classes.movements import MOVEMENTS
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber, Frames, WorldReader, learn_library

EXAMPLES = pathlib.Path(__file__).parents[4] / "kr_systems" / "demos" / "frames"


@pytest.fixture(scope="module")
def frames():
    return Frames()


@pytest.fixture(scope="module")
def reader():
    return WorldReader(
        world=world_with(
            (Table, "table_1", 0.0, 0.70, (1.2, 0.8, 0.04)),
            (Table, "table_2", 4.0, 0.70, (1.2, 0.8, 0.04)),
            (Mug, "mug_1", 0.0, 0.77, (0.09, 0.09, 0.1)),
            (Bowl, "bowl_1", 4.3, 0.75, (0.16, 0.16, 0.06)),
        ),
        context="flat",
    )


def every(frames, sort):
    return [frame for frame in frames.catalogue.frames.values() if isinstance(frame, sort)]


def names(query):
    return {str(found) for found in query.evaluate()}


# One frame ---------------------------------------------------------------------------------


def test_verbs_take_a_name_a_frame_or_a_variable(frames):
    action, thing = frames.actions(), frames.things()
    assert names(entity(action).where(action.involves("Sponge"))) == {"Wiping", "Washing"}
    assert names(entity(action).where(action.involves(frames.frame("Sponge")))) == {"Wiping", "Washing"}
    both = entity(action).where(thing.is_a("Sponge"), action.involves(thing))
    assert names(both) == {"Wiping", "Washing"}
    assert frames.frame("Wiping").involves("Sponge")


def test_every_verb_can_be_asked_of_every_frame(frames):
    for frame in every(frames, KnownFrame):
        verbs = (frame.is_a, frame.involves, frame.belongs_in, frame.could_go_in, frame.calls_for, frame.precedes)
        assert all(verb("Cup") in (True, False) for verb in verbs)
        assert frame.requires("clean") in (True, False) and frame.causes("clean") in (True, False)


def test_a_variable_has_to_come_first(frames):
    with pytest.raises(TypeError, match="has to be one as well"):
        frames.frame("Plate").belongs_in(frames.things())


def test_frames_lead_to_each_other(frames):
    cup = frames.frame("Cup")
    assert cup.location is frames.frame("Shelf")
    assert cup.material.washing_care == "some" and cup.material == "ceramic" and cup.material != "glass"
    assert cup.above == "Vessel" and cup in frames.frame("Vessel").below
    assert frames.frame("JamJar").involves("ScrewCap") and not cup.involves("ScrewCap")


def test_where_things_could_go_as_well(frames):
    thing, place = frames.things(), frames.things()
    other = entity(place).where(thing.is_a("Plate"), thing.could_go_in(place), not_(thing.belongs_in(place)))
    assert {"Cupboard", "Drawer"} <= names(other) and "Shelf" not in names(other)


def test_milk_is_kept_where_its_carton_is(frames):
    milk = frames.frame("Milk")
    assert milk.belongs_in("MilkCarton") and milk.belongs_in("Fridge") and not milk.belongs_in("Shelf")
    assert milk.places == frames.frame("milk carton").places


def test_all_that_is_known_of_a_slot(frames):
    weight = frames.frame("Cup").usual("weight")
    assert (weight.typical, weight.unit, weight.least, weight.most) == (0.3, "kg", 0.15, 0.7)
    assert frames.frame("Cup").chance_of("material", "plastic") == 0.1
    assert frames.frame("Cup").chance_of("material", "wood") == 0.0


def test_a_slip_is_pointed_out_instead_of_finding_nothing(frames):
    thing, action = frames.things(), frames.actions()
    with pytest.raises(NoSuchName, match="Did you mean Vessel"):
        entity(thing).where(thing.is_a("Vesel")).tolist()
    with pytest.raises(NoSuchName, match="Did you mean weight"):
        entity(thing).where(thing.wieght < 1).tolist()
    with pytest.raises(NoSuchName, match="Did you mean hand_empty"):
        entity(action).where(action.after.robot.hand_emty == True).tolist()
    with pytest.raises(NoSuchName, match="Did you mean clean"):
        entity(action).where(action.causes("claen")).tolist()


def test_what_nobody_said_is_different_from_every_value(frames):
    thing = frames.things()
    unknown = next(frame for frame in every(frames, KnownFrame) if frame.sort == "thing" and frame.weight is NOT_KNOWN)
    assert unknown.name not in names(entity(thing).where(thing.weight == 1))
    assert unknown.name in names(entity(thing).where(thing.weight != 1)) & names(entity(thing).where(not_(thing.weight == 1)))
    for query in (thing.weight < 1, thing.weight >= 1):
        with pytest.raises(UnknownHasNoOrder):
            entity(thing).where(query).tolist()
        assert unknown.name not in names(entity(thing).where(thing.weight != None, query))  # noqa: E711
    assert not unknown.weight and not unknown.weight.anything and list(unknown.weight) == []


# Actions, their conditions and their steps ------------------------------------------------------


def test_the_frames_before_and_after_are_looked_into_like_things(frames):
    action = frames.actions()
    before, after = action.before.robot, action.after.robot
    empty = names(entity(action).where(after.hand_empty == True))  # noqa: E712
    assert {"Placing", "Opening", "Storing"} <= empty and not empty & {"PickingUp", "TakingOut", "Pouring"}
    freed = names(entity(action).where(before.hand_empty == False, after.hand_empty == True))  # noqa: E712
    assert "Placing" in freed and "Opening" not in freed
    pouring = frames.frame("Pouring")
    assert pouring.after.source.held is True and pouring.before.target.empty is NOT_KNOWN


def test_only_what_was_different_before_is_caused(frames):
    pouring = frames.frame("Pouring")
    assert not pouring.causes("source.held")
    assert pouring.causes("target.empty", False) and pouring.causes("empty", False) and not pouring.causes("empty")


def test_what_one_causes_another_requires(frames):
    first, state, then = frames.actions(), frames.states(), frames.actions()
    query = set_of(first, state).where(then.is_a("Pouring"), then.requires(state), first.causes(state))
    found = {(str(row[first]), str(row[state])) for row in query.evaluate()}
    assert {("PickingUp", "held == True"), ("Searching", "present == True")} <= found
    of_pouring = entity(state).where(then.is_a("Pouring"), then.requires(state))
    assert "amount <= target.capacity" in names(of_pouring)
    assert names(entity(state).where(state.mentions("weight"))) == {"target.weight <= robot.payload"}
    assert "Opening" in names(entity(first).where(then.is_a("TakingOut"), then.requires(state), first.causes(state)))


def test_enabling_agrees_with_what_was_written_down(frames):
    """For every expectation somebody wrote down which action brings it about.  All of these are found by comparing frames."""
    actions = every(frames, KnownAction)
    written = {(first, then) for then in actions for first in then.wanted_with_it()}
    assert len(written) > 100 and all(first.enables(then) for first, then in written)


def test_what_cannot_be_the_same_thing_enables_nothing(frames):
    opening, furniture, inside = map(frames.frame, ("Opening", "OpeningFurniture", "PlacingInside"))
    assert opening.causes("open") and furniture.causes("open") and inside.requires("open")
    assert furniture.enables(inside) and not opening.enables(inside)
    assert not frames.frame("Placing").enables("Navigating")


def test_the_same_variable_is_the_same_thing(frames):
    first, state, then, thing = frames.actions(), frames.states(), frames.actions(), frames.things()
    same = (first.causes(state, of=thing), then.requires(state, of=thing), then.is_a("Pouring"), state.mentions("held"))
    assert "PickingUp" in names(entity(first).where(thing.is_a("Cup"), *same))
    assert not names(entity(first).where(thing.is_a("Table"), *same))
    pouring = frames.frame("Pouring")
    assert pouring.requires("held", of="Cup") and not pouring.requires("held", of="Sponge")


def test_events_and_end_states_are_asked_the_same(frames):
    anything = frames.all()
    assert {"Falling", "Spilling"} <= names(entity(anything).where(anything.causes("clean", False)))
    assert "TidyRoom" in names(entity(anything).where(anything.requires("clean")))
    assert {"Cup"} <= set(frames.frame("BreakfastTable").things)
    with_cup = names(entity(anything).where(anything.involves("Cup")))
    assert "BreakfastTable" in with_cup and "Placing" not in with_cup


def test_a_part_in_a_certain_role(frames):
    action, thing = frames.actions(), frames.things()
    tools = names(entity(thing).where(action.is_a("Drying"), action.involves(thing, role="tool")))
    assert "DishTowel" in tools and "DishTowel" not in names(
        entity(thing).where(action.is_a("Drying"), action.involves(thing, role="target"))
    )
    with pytest.raises(NoSuchName):
        frames.frame("Drying").involves("DishTowel", role="tol")


def test_order(frames):
    anything = frames.all()
    assert {"PickingUp", "Boiling"} <= names(entity(anything).where(anything.precedes("Pouring")))
    assert frames.frame("BreakfastInProgress").precedes("BreakfastFinished")
    assert frames.frame("Holding").precedes("Tilting")


def test_conditions_are_objects(frames):
    lift = next(need for need in frames.frame("PickingUp").needs if need.mentions("payload"))
    assert lift.condition == Comparison(SlotOf("target", "weight"), Sign.AT_MOST, SlotOf("robot", "payload"))
    action = frames.actions()
    need = variable_from(action.needs)
    assert names(entity(action).where(need.mentions("weight"))) == {"PickingUp"}
    assert "Pouring" in names(entity(action).where(need.condition.sign == Sign.AT_MOST))


def test_expectations_written_as_methods_are_objects_as_well(frames):
    placing = frames.frame("Placing")
    assert placing.requires("target.held") and placing.requires("robot.location", "destination")
    (held,) = [need for need in placing.needs if need.requires("target.held")]
    assert held.brought_about_by is frames.frame("PickingUp") and held.fillers == {"target": "target"}
    assert placing.calls_for("PickingUp") and frames.frame("PickingUp").precedes(placing)


def test_every_step_refers_to_what_exists(frames):
    steps = [step for action in every(frames, KnownAction) for step in action.steps]
    assert len(steps) > 130
    for step in steps:
        assert step.words and len(step.things) == len(step.fillers), step
        assert step.does is None or isinstance(step.does, (KnownAction, KnownMovement)), step
    assert len([step for step in steps if step.does is None]) < 10


def test_no_action_is_a_step_of_itself(frames):
    for action in every(frames, KnownAction):
        assert not any(isinstance(step.does, KnownAction) and step.does.involves(action) for step in action.steps)


def test_steps_have_an_order_and_can_be_actions(frames):
    action, first, later = frames.actions(), frames.steps(), frames.steps()
    assert {"Pouring", "Heating", "BrewingTea"} <= names(entity(action).where(action.involves("Tilting")))
    found = set_of(first.of, later).where(first.is_a("Dipping"), later.is_a("Lifting"), first.precedes(later))
    assert {str(row[first.of]) for row in found.evaluate()} == {"Scooping"}


def test_movements_are_no_actions(frames):
    knowledge = KnowledgeBase(describer=AnnotationDescriber(other=household()))
    learn_library(knowledge)
    assert not any(knowledge.knows_action(name) or knowledge.knows(name) for name in MOVEMENTS)
    assert set(every(frames, KnownMovement)) == set(MOVEMENTS)


# Events, rooms and what goes on in them ------------------------------------------------------------


def test_what_may_break_something(frames):
    event = frames.events()
    assert "Falling" in names(entity(event).where(event.causes("broken")))
    falling = frames.frame("Falling")
    breaks = next(change for change in falling.may_change if change.slot == "broken")
    assert breaks.chance_for("WineGlass") == breaks.chance_for("Glass") == 0.8 and breaks.chance_for("Fork") == 0.02
    assert falling.chance_of("broken", of="Glass") == 0.8 and falling.calls_for("Discarding")
    thing = frames.things()
    often = entity(thing).where(event.is_a("Falling"), event.chance_of("broken", of=thing) > 0.5)
    assert {"Glass", "WineGlass"} <= names(often) and "Fork" not in names(often)


def test_rooms_situations_stories_and_end_states(frames):
    room, situation, story, end = frames.rooms(), frames.situations(), frames.stories(), frames.end_states()
    assert names(entity(room).where(room.involves("Sofa"))) == {"LivingRoom"}
    assert "BreakfastInProgress" in names(entity(situation).where(situation.involves("JamJar")))
    assert frames.frame("BreakfastInProgress").followed_by == "BreakfastFinished"
    assert names(entity(story).where(story.involves("Falling"))) == {"Mishap"}
    assert "BreakfastTable" in names(entity(end).where(end.involves("Cup")))
    assert frames.frame("Sofa").belongs_in("LivingRoom") and not frames.frame("Sofa").belongs_in("Bathroom")
    assert frames.frame("BreakfastFinished").calls_for("TidyRoom") and frames.frame("TidyRoom").calls_for("Wiping")
    rules = frames.frame("TidyRoom").rules
    assert any(rule.holds_for == "Surface" and rule.requires("clean") for rule in rules)


def test_conditions_can_be_joined(frames):
    thing = frames.things()
    query = entity(thing).where(or_(thing.belongs_in("Fridge"), thing.belongs_in("Shelf")), thing.is_a("Vessel"))
    assert {"MilkCarton", "Bowl"} <= names(query)


# Together with a room --------------------------------------------------------------------------


def test_what_stands_where_it_does_not_belong(frames, reader):
    seen = frames.in_world(reader)
    out_of_place = entity(seen.annotation).where(seen.is_in_place == False)  # noqa: E712
    assert {thing.name.name for thing in out_of_place.evaluate()} == {"mug_1", "bowl_1"}
    on_table = entity(seen).where(seen.material == "ceramic", seen.stands_on.name == "table_2")  # noqa: E712
    assert names(on_table) == {"bowl_1"}


def test_what_was_seen_can_be_asked_for(frames, reader):
    action, seen = frames.actions(), frames.in_world(reader)
    query = set_of(action, seen.annotation).where(action.involves(seen, role="target"), action.is_a("Pouring"))
    assert query.tolist() == [] and names(entity(seen).where(seen.belongs_in("Shelf"))) == {"mug_1", "bowl_1"}
    place = frames.things()
    better = entity(place).where(seen.name == "mug_1", seen.belongs_in(place))
    assert names(better) == {"Shelf", "Furniture", "Surface"}
    vessels = entity(seen).where(
        HasType(variable=seen, types_=frames.kind("Vessel"))
    )  # by its class, like an annotation
    assert (
        names(vessels) == {"mug_1", "bowl_1"} == names(entity(seen).where(seen.has_slot("washed"), seen.is_a("Vessel")))
    )


def test_annotations_are_variables_as_everywhere(frames, reader):
    """Next to the predicates of the semantic digital twin, and without its frames being asked for first."""
    annotations = reader.world.semantic_annotations
    mug, table = variable(Mug, annotations), variable(Table, annotations)
    thing, action = variable(HasRootBody, annotations), frames.actions()
    assert names(entity(thing.name.name).where(frames.frame(thing).material == "ceramic")) == {"mug_1", "bowl_1"}
    on = SupportedBy(supported=mug.bodies[0], supporting=table.bodies[0])
    out_of_place = set_of(mug, table.name.name).where(on, not_(frames.frame(mug).belongs_in(table)))
    assert [row[table.name.name] for row in out_of_place.evaluate()] == ["table_1"]
    into = entity(thing.name.name).where(action.is_a("Pouring"), action.causes("empty", False, of=thing))
    assert names(into) == {"mug_1", "bowl_1"}


def test_classes_of_annotations_are_names_as_well(frames):
    assert frames.frame(Mug) is frames.frame("Mug") and frames.frame("Mug").is_a(Mug)
    with pytest.raises(NoSuchName):
        frames.frame(HasRootBody)
    with pytest.raises(TypeError, match="no frame and no name of one"):
        frames.frame(3)


def test_variables_can_be_written_out(frames):
    action = variable(KnownAction, frames.stored)
    assert names(entity(action)) == names(entity(frames.actions()))


# Together with one answer ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def shown(frames, reader):
    knowledge = KnowledgeBase(describer=AnnotationDescriber(other=household()))
    generator = FrameGenerator(knowledge=knowledge)
    answer = generator.understand("put the mug next to the bowl", reader.beliefs()).representation()
    return frames.in_answer(answer, reader)


def test_what_an_answer_only_supposes(shown):
    thing = shown.things()
    found = entity(thing.annotation).where(thing.is_a("Mug"), thing.is_supposed("weight"))
    assert [mug.name.name for mug in found.evaluate()] == ["mug_1"]
    assert shown.frame("Mug").belongs_in("Shelf") and shown.frame("Mug").weight > 0


def test_what_is_missing_for_what_was_asked_for(shown):
    action = shown.actions()
    need = variable_from(action.lacks)
    query = set_of(need, need.brought_about_by).where(action.is_wanted)
    assert "PickingUp" in {str(row[need.brought_about_by]) for row in query.evaluate()}
    placing = shown.frame("PlacingBeside")
    assert placing.after.robot.hand_empty is True and placing.causes("target.held", False)


def test_in_an_answer_it_is_the_very_same_thing(shown, reader):
    first, then, mug = shown.actions(), shown.actions(), variable(Mug, reader.world.semantic_annotations)
    lifting, placing = shown.frame("PickingUp"), shown.frame("PlacingBeside")
    assert lifting.enables(placing) and lifting.causes("held", of=shown.frame("Mug"))
    assert not lifting.causes("held", of=shown.frame("Bowl")) and not placing.requires("held", of="Bowl")
    of_mug = set_of(first, then).where(first.causes("held", of=mug), then.requires("held", of=mug))
    assert [(str(row[first]), str(row[then])) for row in of_mug.evaluate()] == [("PickingUp", "PlacingBeside")]
    ways = [frame for frame in shown.answer.frames if frame.kind == "Navigating"]
    assert len(ways) == 2
    for way in ways:  # each leads to one of the two places
        assert len([then for then in (lifting, placing) if shown.frame(way.id).enables(then)]) == 1


def test_steps_of_an_answer_are_done_to_its_things(shown):
    action = shown.actions()
    step = variable_from(action.steps)
    found = list(entity(step).where(step.does == "SettingDown", contains(step.things, "Mug")).evaluate())
    assert [step.things for step in found] == [["Mug", "Bowl"]]


# Whoever asks changes nothing -----------------------------------------------------------------------


class Nobody(LanguageModel):
    name = "nobody"

    def answer(self, prompt, schema):
        raise AssertionError("nobody should be asked")


def test_asking_neither_learns_nor_asks_a_model():
    knowledge = KnowledgeBase(describer=AnnotationDescriber(other=household(ModelDescriber(model=Nobody()))))
    learn_library(knowledge)
    before = knowledge._packed()
    frames = Frames(knowledge)
    assert frames.frame("Plate").second_best_places and knowledge._packed() == before


def test_the_examples_have_answers(frames):
    script = runpy.run_path(str(EXAMPLES / "example_asking.py"))
    assert all(query.tolist() for query in script["queries"](frames).values())
