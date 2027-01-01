"""Follows an event in a world that is only a set of what holds."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from kr_systems import Trust

from kr_systems.knowledge_systems.image_schemas import (
    Course,
    Following,
    ImageSchemaError,
    ImageSchemas,
    NoSuchEvent,
    Prepared,
    SourcePathGoal,
    Standing,
)

ON, HELD, THERE = "Support(object, support)", "Link(object, hand)", "Support(object, other support)"


class World:
    """Says nothing of what nobody can see here."""

    def __init__(self, *visible):
        self.visible, self.holds = visible or (ON, HELD, THERE), set()

    def __call__(self, schema):
        return str(schema) in self.holds if str(schema) in self.visible else None


def follow(*moments, world=None):
    world = world or World()
    following = Following(event=ImageSchemas().imagine("Transporting"), looks=world, source="a test")
    for at, holds in enumerate(moments):
        world.holds = set(holds)
        following.look(at=at)
    return following


def numbers(following):
    return [[scene.number + 1 for scene in each.scenes] for each in following.glimpses]


def test_scene_after_scene():
    following = follow({ON}, {ON}, {ON, HELD}, {HELD}, {HELD, THERE}, {THERE})
    assert numbers(following) == [[1], [2], [3], [4], [5]]  # the second moment brought nothing new
    assert following.finish(at=9) == [] and following.surprises == [] and following.unseen == []
    assert [str(each.standing) for each in following.event.scenes] == [str(following.event.scenes[0].standing)] * 5
    assert all(each.agrees for scene in following.event.scenes for each in scene.evidence)


def test_a_thing_that_is_let_go_in_the_air_is_noticed_at_once():
    following = follow({ON}, {ON, HELD}, {HELD}, set())
    assert numbers(following) == [[1], [2], [3], []]
    assert [each.at for each in following.surprises] == [3]
    assert [str(each) for each in following.finish(at=9)] == [THERE]
    assert [each.number + 1 for each in following.unseen] == [4, 5]
    assert [each.agrees for each in following.event.scenes[-1].evidence] == [False]


def test_an_event_does_not_go_back():
    following = follow({ON}, {ON, HELD}, {HELD}, {ON, HELD}, {ON})
    assert numbers(following) == [[1], [2], [3], [], []]  # put back where it was


def test_a_scene_can_pass_unseen():
    following = follow({ON}, {HELD}, {THERE})
    assert numbers(following) == [[1], [3], [5]] and [each.number + 1 for each in following.unseen] == [2, 4]


def test_several_scenes_if_the_world_cannot_tell_them_apart():
    following = follow({ON}, set(), {THERE}, world=World(ON, THERE))
    assert numbers(following) == [[1, 2], [3], [4, 5]]


def test_what_has_to_stay_and_what_comes_next():
    following = follow({ON}, {ON, HELD}, {HELD})
    expected = {str(each.schema): each for each in following.expected}
    assert expected[THERE].course is Course.BEGINS and expected[THERE].holds is False and not expected[THERE].is_missing
    assert expected[HELD].course is Course.STAYS and expected[HELD].holds and expected[HELD].needed_for
    following.looks.holds = set()
    following.look(at=9)
    assert [str(each.schema) for each in following.expected if each.is_missing] == [HELD]  # it slipped out of the hand


def test_movements_tell_scenes_apart_that_look_the_same():
    world, moving = World(ON), {"hand"}

    def looks(schema):
        return schema.named[0] in moving if isinstance(schema, SourcePathGoal) else world(schema)

    world.holds = {ON}
    following = Following(event=ImageSchemas().imagine("Transporting"), looks=looks, source="a test")
    following.look(at=0)
    moving.clear()
    following.look(at=1)
    assert [[each.number + 1 for each in glimpse.likeliest] for glimpse in following.glimpses] == [[1], [2]]
    assert numbers(following) == [[1, 2], [1, 2]]  # a movement can pause, so it rules nothing out


def test_what_was_seen_is_kept_and_counts_the_next_time(tmp_path):
    system = ImageSchemas(seen=tmp_path / "seen.json")
    good, bad = [{ON}, {ON, HELD}, {HELD}, {HELD, THERE}, {THERE}], [{ON}, {ON, HELD}, {HELD}, set()]
    for moments in (good, bad):
        following = follow(*moments)
        following.finish(at=9)
        system.remember(following)
    event = ImageSchemas(seen=tmp_path / "seen.json").imagine("Transporting")
    assert [each.standing for each in event.scenes] == [Standing.AGREED] * 3 + [Standing.MIXED] * 2
    [there] = [each for each in event.schemas if str(each) == THERE]
    assert there.standing is Standing.MIXED and there.is_hypothesis


def test_a_model_is_shown_what_was_seen_and_decides(tmp_path):
    system = ImageSchemas(seen=tmp_path / "seen.json")
    with system.asking(Prepared(answers={})), pytest.raises(ImageSchemaError, match="Nobody has seen"):
        system.reconsider("Transporting")
    following = follow({ON}, {ON, HELD}, {HELD}, set())
    following.finish(at=9)
    system.remember(following)
    shown = []

    class Same(Prepared):
        def answer(self, question):
            shown.append(str(question))
            return super().answer(question)

    described = system._library["events"]["Transporting"]["answer"]
    reworded = described | {"scenes": [each | {"words": "something happens"} for each in described["scenes"]]}
    with system.asking(Prepared(answers={"Transporting": reworded})):
        assert not system.reconsider("Transporting") and len(system.runs_of("Transporting")) == 1  # what was seen still counts
    with system.asking(Prepared(answers={})), pytest.raises(ImageSchemaError, match="not reconsidered"):
        system.reconsider("Transporting")
    answer = system._library["events"]["PickingUp"]["answer"]  # another description of what happens
    answer = answer | {"participants": [*answer["participants"], {"name": "other support", "kind": "place"}]}
    answer = answer | {"at_start": [*answer["at_start"], {"schema": "Contact", "first": "other support", "second": "support"}]}
    with system.asking(Same(answers={"Transporting": answer})):
        assert system.reconsider("Transporting")
    assert "at the end this was not so: Support(object, other support)" in shown[0]
    assert system.runs_of("Transporting") == [] and system.imagine("Transporting").scenes[0].standing is Standing.OPEN


def test_the_description_of_an_action_of_cram_is_the_question():
    class CuttingAction:
        """Cuts an object into slices with a tool."""

    model = Prepared(answers={})
    system = ImageSchemas()
    with system.asking(model) as asked:
        assert not system.ask_again(CuttingAction)
    assert asked.calls[0].subject == "cuttingaction"


TIPPED, OVER, IN_THE_GOAL = "Tilted(object)", "Above(object, goal)", "Containment(contents, goal)"


def pour(*moments, visible=(HELD, TIPPED, OVER)):
    world = World(*visible)
    following = Following(event=ImageSchemas().imagine("Pouring"), looks=world, source="a test")
    for at, holds in enumerate(moments):
        world.holds = set(holds)
        following.look(at=at)
    return following


POURED_NOTHING = [{HELD}, {HELD, OVER}, {HELD, OVER, TIPPED}, {HELD, OVER}, {HELD}]


def test_what_nobody_can_see_is_not_shown_to_have_come():
    following = pour(*POURED_NOTHING)
    assert following.finish(at=9) == []
    assert IN_THE_GOAL in map(str, following.untold)
    assert [each.number + 1 for each in following.seen] == [1, 2]
    assert [each.number + 1 for each in following.undecided] == [3, 4, 5, 6]
    assert [each.standing for each in following.event.scenes] == [Standing.AGREED] * 2 + [Standing.OPEN] * 4


def test_if_it_can_be_seen_that_nothing_came_it_is_missing():
    following = pour(*POURED_NOTHING, visible=(HELD, TIPPED, OVER, IN_THE_GOAL))
    assert IN_THE_GOAL in map(str, following.finish(at=9))
    assert [each.number + 1 for each in following.seen] == [1, 2, 3]
    assert following.event.scenes[-1].standing is Standing.DISAGREED


def test_what_looks_like_the_start_and_the_end_shows_neither():
    following = pour({HELD})
    following.finish(at=9)
    assert following.seen == [] and [each.number + 1 for each in following.undecided] == [1, 6]


def test_scenes_that_nobody_could_tell_are_no_evidence_later(tmp_path):
    system = ImageSchemas(seen=tmp_path / "seen.json")
    following = pour(*POURED_NOTHING)
    following.finish(at=9)
    system.remember(following)
    assert [each.standing for each in system.imagine("Pouring").scenes] == [Standing.AGREED] * 2 + [Standing.OPEN] * 4


# %% how far it can be relied on

GOOD, DROPPED = [{ON}, {ON, HELD}, {HELD}, {HELD, THERE}, {THERE}], [{ON}, {ON, HELD}, {HELD}, set()]


def remember(system, moments, is_simulation=True):
    following = follow(*moments)
    following.is_simulation = is_simulation
    following.finish(at=9)
    system.remember(following)
    return following


def test_one_run_that_went_wrong_does_not_outweigh_those_that_went_well():
    system = ImageSchemas()
    remember(system, DROPPED)
    assert system.imagine("Transporting").scenes[-1].trust is Trust.DOUBTED
    for _ in range(2):
        remember(system, GOOD)
    assert {each.trust for each in system.imagine("Transporting").scenes} == {Trust.SIMULATED}
    assert len(system.runs_of("Transporting")) == 3, "the run that went wrong is still known"


def test_what_a_real_robot_did_was_seen_and_not_simulated():
    system = ImageSchemas()
    following = remember(system, GOOD, is_simulation=False)
    assert {each.trust for each in following.event.scenes} == {Trust.SEEN}
    assert {each.trust for each in system.imagine("Transporting").scenes} == {Trust.SEEN}
    for _ in range(3):
        remember(system, DROPPED)
    assert {each.trust for each in system.imagine("Transporting").scenes} == {Trust.SEEN}, "what was only simulated says nothing against it"


OVER_IT = "Above(object, support)"


def pick_up(*moments):
    world = World(ON, HELD, OVER_IT)
    following = Following(event=ImageSchemas().imagine("PickingUp"), looks=world, source="a test")
    for at, holds in enumerate(moments):
        world.holds = set(holds)
        following.look(at=at)
    return following


def test_a_hand_may_go_on_with_what_it_has_picked_up():
    following = pick_up({ON}, {ON, HELD}, {HELD, OVER_IT}, {HELD})
    assert following.finish(at=9) == [] and following.surprises == []


@pytest.mark.parametrize("moments", [[{ON}, {ON, HELD}, {HELD, OVER_IT}, set()], [{ON}, {ON, HELD}, {HELD}]])
def test_what_was_dropped_or_never_above_it_is_still_missing(moments):
    assert OVER_IT in map(str, pick_up(*moments).finish(at=9))


# %% what is kept in the files


def test_two_that_share_a_file_keep_the_runs_of_both(tmp_path):
    systems = [ImageSchemas(seen=tmp_path / "seen.json") for _ in range(4)]
    with ThreadPoolExecutor() as threads:
        list(threads.map(lambda system: remember(system, GOOD), systems * 3))
    assert len(ImageSchemas(seen=tmp_path / "seen.json").runs_of("Transporting")) == 12


def test_a_run_is_not_credited_to_a_description_that_came_later():
    system = ImageSchemas()
    following = follow(*GOOD)
    described = system._library["events"]["Transporting"]["answer"]
    shorter = described | {"scenes": described["scenes"][:3]}
    with system.asking(Prepared(answers={"Transporting": shorter})):
        assert system.ask_again("Transporting")
    following.finish(at=9)
    system.remember(following)
    assert system.runs_of("Transporting") == []


@pytest.mark.parametrize("damage", [{"participants": []}, {"participants": "nobody"}])
def test_a_bad_entry_hides_no_other_and_not_what_the_system_came_with(tmp_path, damage):
    came_with = ImageSchemas()
    answer = came_with._library["events"]["PickingUp"]["answer"] | damage
    file = tmp_path / "learned.json"
    file.write_text(json.dumps({"events": {name: {"model": "somebody", "when": "", "answer": answer} for name in ("PickingUp", "lift it")}}))
    system = ImageSchemas(learned=file)
    assert [each.name for each in system.events] == [each.name for each in came_with.events]
    assert system.imagine("PickingUp").said_by == came_with.imagine("PickingUp").said_by
    assert set(system.unusable) == {"PickingUp", "lift it"}
    with pytest.raises(NoSuchEvent, match="cannot be right"):
        system.imagine("lift it")
