"""How the agent answers: once, about one world, and without changing it."""

import random
from copy import deepcopy

import numpy as np
import pytest
from kr_systems import ChangesWith, FactSource, Moment, ValueOf, WorldFact, YesOrNo
from krrood.entity_query_language.factories import entity, set_of, variable
from krrood_image.color import Color
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Door
from kr_systems.cram_interface.world import Inertial

from kr_systems.world.world_agent import footing, places, predicates, recognition, things
from .kitchen import Note, lift, make, turn
from kr_systems.world.world_agent import (
    AnnotationsOf,
    BoxAround,
    CarrierOf,
    DistanceBeside,
    GapBelow,
    HangsFrom,
    HeightOfTopOf,
    IsRecognised,
    IsShutAway,
    KnownMassOf,
    IsStraightAbove,
    MassDensityOf,
    MassOf,
    MaterialElasticityOf,
    MovesWith,
    NamesNotedOf,
    NotedOf,
    NotesOn,
    PartsOf,
    PositionOf,
    RestsOn,
    RoomInside,
    RoomOf,
    ShownColor,
    SlidingFrictionOf,
    StandsOpen,
    WholesOf,
    agent_for,
    AskedAboutAnotherWorld,
    AskingChangedTheWorld,
    BodiesWithoutMeaning,
    FillLevelGainSince,
    FillLevelOf,
    FreePlacesOn,
    HasMovedSince,
    HasRoomFor,
    HasWholeFootOn,
    IsHousingOf,
    IsOpen,
    IsUpright,
    OpeningOf,
    DoorsOf,
    RiseSince,
    ShelvesOf,
    ShutDoorBefore,
    StandsOn,
    SurfaceNotPrepared,
    TiltOf,
    WorldAgent,
)


def test_a_predicate_of_cram_is_a_question(world, kitchen):
    fact = world.ask(SupportedBy(supported=kitchen.mug.root, supporting=kitchen.table.root), asked_by="frames")
    assert fact.holds is True and fact.source is FactSource.MEASURED
    assert fact.asked_by == "frames" and fact.moment == world.moment


def test_a_query_is_a_question(world, kitchen):
    turn(kitchen.left_door, 1.0)
    door = variable(Door, kitchen.world.semantic_annotations)
    assert world.ask(entity(door).where(IsOpen(part=door))).holds == [kitchen.left_door]


def test_what_stands_on_what_is_one_question_for_the_whole_room(world, kitchen):
    upper = variable(HasRootBody, [kitchen.mug, kitchen.vase, kitchen.fallen])
    lower = variable(HasRootBody, [kitchen.table, kitchen.shelf])
    pairs = world.ask(set_of(upper, lower).where(SupportedBy(supported=upper.root, supporting=lower.root))).holds
    assert [(each[upper], each[lower]) for each in pairs] == [
        (kitchen.mug, kitchen.table), (kitchen.vase, kitchen.table), (kitchen.fallen, kitchen.table)
    ]  # fmt: skip


def questions(kitchen, before):
    """One of each sort."""
    room = {"furniture": kitchen.cupboard, "thing": kitchen.mug}
    return [
        IsOpen(part=kitchen.left_door), OpeningOf(part=kitchen.drawer), FillLevelOf(thing=kitchen.mug), TiltOf(thing=kitchen.mug),
        IsUpright(thing=kitchen.fallen), StandsOn(thing=kitchen.mug, furniture=kitchen.table), ShelvesOf(furniture=kitchen.cupboard),
        DoorsOf(furniture=kitchen.cupboard), IsHousingOf(outer=kitchen.cupboard, inner=kitchen.table), FreePlacesOn(**room), HasRoomFor(**room),
        HasWholeFootOn(**room), ShutDoorBefore(**room), HasMovedSince(thing=kitchen.mug, before=before), RiseSince(thing=kitchen.mug, before=before),
        FillLevelGainSince(thing=kitchen.mug, before=before),
        # of single things
        *(each(thing=kitchen.mug) for each in (
            AnnotationsOf, NotesOn, NamesNotedOf, RoomInside, BoxAround, HeightOfTopOf, MassOf, KnownMassOf, MassDensityOf, MaterialElasticityOf, SlidingFrictionOf, ShownColor, HangsFrom, PositionOf, RoomOf,
        )),
        NotedOf(thing=kitchen.mug, name="material"), PartsOf(whole=kitchen.cupboard), WholesOf(part=kitchen.left_door),
        # of what CRAM recognised
        IsRecognised(thing=kitchen.table), BodiesWithoutMeaning(world=kitchen.world),
        # of where they are
        DistanceBeside(point=np.zeros(3), thing=kitchen.table), GapBelow(point=np.array([0, 0, 1.0]), thing=kitchen.table),
        RestsOn(thing=kitchen.mug, carrier=kitchen.table), CarrierOf(thing=kitchen.mug, among=[kitchen.table, kitchen.shelf]),
        IsStraightAbove(upper=kitchen.mug, lower=kitchen.table), MovesWith(thing=kitchen.mug, carrier=kitchen.table),
        StandsOpen(furniture=kitchen.cupboard), IsShutAway(furniture=kitchen.shelf),
    ]  # fmt: skip


def test_no_question_changes_the_world(kitchen):
    world = WorldAgent(world=kitchen.world)
    before = world.prepare()
    asked = questions(kitchen, before)
    concrete = {
        each
        for module in (footing, predicates, places, recognition, things)
        for each in vars(module).values()
        if isinstance(each, type) and each.__module__ == module.__name__ and issubclass(each, YesOrNo | ValueOf)
    }
    assert {type(each) for each in asked} == concrete, "a new predicate has to be tried here too"
    moment = world.moment
    for each in asked:
        world.ask(each)
        assert world.moment == moment, type(each).__name__


def test_preparing_twice_changes_nothing(world):
    moment = world.moment
    world.prepare()
    assert world.moment == moment


def test_the_same_question_has_the_same_answer_until_something_moves(world, kitchen):
    first, again = (world.ask(IsOpen(part=kitchen.left_door)) for _ in range(2))
    assert first is again and len(world.facts) == 1
    assert world.ask(IsOpen(part=kitchen.left_door, at_least=0.9)) is not first
    turn(kitchen.left_door, 1.0)
    later = world.ask(IsOpen(part=kitchen.left_door))
    assert (first.holds, later.holds) == (False, True) and first.moment != later.moment
    assert len(world.facts) == 3, "what was so before is kept too"


def test_what_something_is_like_is_not_asked_again_after_something_moved(world, kitchen):
    asked = [BoxAround(thing=kitchen.mug), PartsOf(whole=kitchen.cupboard), ShelvesOf(furniture=kitchen.cupboard), TiltOf(thing=kitchen.mug)]  # fmt: skip
    first = [world.ask(each) for each in asked]
    turn(kitchen.left_door, 1.0)
    again = [world.ask(each) for each in asked]
    assert [one is other for one, other in zip(first, again)] == [True, True, True, False]


def test_what_something_is_like_is_asked_again_once_there_is_something_new(world, kitchen):
    asked = ShelvesOf(furniture=kitchen.cupboard)
    first = world.ask(asked)
    with kitchen.world.modify_world():
        kitchen.world.remove_semantic_annotation(semantic_annotation=kitchen.shelf)
    assert (first.holds, world.ask(asked).holds) == ([kitchen.shelf], [])


def test_what_is_set_directly_is_noticed(world, kitchen):
    body = kitchen.mug.root
    mass, color = MassOf(thing=kitchen.mug), ShownColor(thing=kitchen.mug)
    before, moment = [world.ask(each).holds for each in (mass, color)], world.moment
    heavier, red = Inertial().mass + 1, Color.from_red_green_blue(green=0.0, blue=0.0)
    body.inertial = Inertial(mass=heavier)
    for each in body.visual.shapes:
        each.color = red
    assert before != [heavier, red] and world.moment == moment
    assert [world.ask(each).holds for each in (mass, color)] == [heavier, red]


def test_a_query_stays_as_long_as_the_most_changeable_of_its_predicates(world, kitchen):
    thing = variable(HasRootBody, [kitchen.mug, kitchen.vase])
    sized, stands, heavy = BoxAround(thing=thing) != None, IsUpright(thing=thing), MassOf(thing=thing) > 0.0  # noqa: E711
    asked = [entity(thing).where(*each) for each in ([sized], [sized, stands], [sized, stands, heavy], [thing.root != None])]  # noqa: E711
    assert [world.what_changes(question=each) for each in asked] == [
        ChangesWith.WHAT_THERE_IS, ChangesWith.WHERE_THINGS_ARE, ChangesWith.ANYTHING, ChangesWith.WHERE_THINGS_ARE
    ]  # fmt: skip


def test_free_places_are_the_same_each_time_and_nobody_elses_random_numbers_change(world, kitchen):
    def places(agent):
        found = agent.ask(FreePlacesOn(furniture=kitchen.table, thing=kitchen.mug)).holds
        return np.array([each.to_np() for each in found])

    np.random.seed(5), random.seed(5)
    expected = np.random.rand(), random.random()
    np.random.seed(5), random.seed(5)
    first = places(world)
    assert (np.random.rand(), random.random()) == expected
    assert np.array_equal(first, places(WorldAgent(world=kitchen.world)))
    assert not np.array_equal(first, places(WorldAgent(world=kitchen.world, seed=1)))


def test_a_question_about_two_worlds_is_refused(world, kitchen):
    copy = deepcopy(kitchen.world)
    table = copy.get_body_by_name(name="table")
    with pytest.raises(AskedAboutAnotherWorld):
        world.ask(SupportedBy(supported=kitchen.mug.root, supporting=table))
    door = variable(Door, copy.semantic_annotations)
    with pytest.raises(AskedAboutAnotherWorld):
        world.ask(entity(door).where(IsOpen(part=door)))
    thing = variable(HasRootBody, [kitchen.mug])
    with pytest.raises(AskedAboutAnotherWorld):
        world.ask(entity(thing).where(SupportedBy(supported=thing.root, supporting=table)))
    assert not world.facts
    own = WorldAgent(world=copy)
    assert own.ask(entity(door).where(IsOpen(part=door))).holds == [] and not world.facts


def test_room_is_only_asked_for_after_preparing(kitchen):
    unprepared, moment = WorldAgent(world=kitchen.world), WorldAgent(world=kitchen.world).moment
    thing = variable(HasRootBody, [kitchen.mug])
    for each in (
        HasRoomFor(furniture=kitchen.table, thing=kitchen.mug),
        entity(thing).where(HasRoomFor(furniture=kitchen.table, thing=thing)),
    ):
        with pytest.raises(SurfaceNotPrepared):
            unprepared.ask(each)
    assert unprepared.moment == moment
    assert unprepared.ask(IsOpen(part=kitchen.drawer)).holds is False


def test_a_question_that_changes_the_world_is_an_error(world, kitchen):
    from dataclasses import dataclass

    @dataclass(eq=False, kw_only=True)
    class Meddles(YesOrNo):
        thing: HasRootBody

        @property
        def said(self):
            turn(self.thing, 1.0)
            return True

    with pytest.raises(AskingChangedTheWorld):
        world.ask(Meddles(thing=kitchen.drawer))
    assert not world.facts


def test_an_error_stays_an_error(world, kitchen):
    from dataclasses import dataclass

    @dataclass(eq=False, kw_only=True)
    class Fails(YesOrNo):
        @property
        def said(self):
            raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        world.ask(Fails())
    assert not world.facts


def test_who_relied_on_what_was_only_noted_can_be_queried(world, kitchen):
    with kitchen.world.modify_world():
        kitchen.world.add_semantic_annotation(semantic_annotation=Note(root=kitchen.mug.root, fill_level=0.5))
    world.ask(FillLevelOf(thing=kitchen.mug), asked_by="properties")
    world.ask(FillLevelOf(thing=kitchen.mug), asked_by="frames")
    world.ask(IsOpen(part=kitchen.drawer), asked_by="properties")
    fact = variable(WorldFact, world.facts)
    found = entity(fact).where(fact.asked_by == "properties", fact.source == FactSource.NOTED).tolist()
    assert [each.holds for each in found] == [0.5]
    assert [each.asked_by for each in world.facts] == ["properties", "frames", "properties"]


def test_a_query_says_if_its_predicates_have_sources_of_their_own(world, kitchen):
    thing = variable(HasRootBody, [kitchen.mug, kitchen.vase])
    filled = entity(thing).where(
        FillLevelOf(thing=thing) != None,  # noqa: E711
        FillLevelOf(thing=thing) > 0.1,
    )
    assert world.ask(filled).source is FactSource.SEVERAL
    assert world.ask(entity(thing).where(IsUpright(thing=thing))).source is FactSource.MEASURED


def test_the_moment_changes_with_both_versions(world, kitchen):
    start = world.moment
    turn(kitchen.drawer, 0.3)
    moved = world.moment
    lift(kitchen.world, kitchen.mug, 0.1)
    assert isinstance(start, Moment) and len({start, moved, world.moment}) == 3


def test_a_list_with_the_same_things_is_the_same_question(world, kitchen):
    asked = [world.ask(CarrierOf(thing=kitchen.mug, among=[kitchen.table, kitchen.shelf])) for _ in range(2)]
    assert asked[0] is asked[1] and asked[0].holds is kitchen.table


def test_a_stranger_in_a_list_is_found(world, kitchen):
    with pytest.raises(AskedAboutAnotherWorld):
        world.ask(CarrierOf(thing=kitchen.mug, among=[make().table]))


def test_a_system_without_an_agent_gets_the_one_that_is_there(world, kitchen):
    assert agent_for(kitchen.world) is world
    newer = WorldAgent(world=kitchen.world)
    assert agent_for(kitchen.world) is newer, "such as in the next step"
    del newer
    assert agent_for(kitchen.world) is world


def test_a_world_without_an_agent_gets_one(kitchen):
    agent = agent_for(kitchen.world)
    assert agent.world is kitchen.world and agent_for(kitchen.world) is agent
    other = make().world
    assert agent_for(other).world is other
