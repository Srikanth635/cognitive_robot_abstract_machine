"""What happens one after another: stories, how far they have come, and new ones made of what keeps happening."""

import dataclasses
import json

import pytest
from .test_situations import SIT, morning

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    EventInput,
    ExampleDescriber,
    FrameGenerator,
    InstructionInput,
    KnowledgeBase,
    ModelDescriber,
)
from kr_systems.knowledge_systems.frames.frame_classes.stories import Casting, Stage, StoryDescription, StoryRole
from kr_systems.knowledge_systems.frames.knowledge.checks import check_story
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.storytelling import Happening, Participant, StoryMatcher
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel


def generator(describer=None):
    return FrameGenerator(knowledge=KnowledgeBase(describer=describer or ExampleDescriber()))


def laid(**more):
    return morning(without=["jam_1"], used=False, **more)


def statuses(story):
    return {stage.name: stage.status for stage in story.stages}


# How far a story has come --------------------------------------------------------------


def test_the_present_is_a_stage_of_a_story():
    story = generator().recognise(laid()).representation().story
    assert story.frame == "Meal"  # nothing says that it is breakfast
    assert statuses(story) == {
        "cooking": "not seen",
        "laid": "now",
        "eating": "to come",
        "left": "to come",
        "cleared": "to come",
    }


def test_stages_follow_each_other_and_share_what_fills_them():
    known = generator()
    known.recognise(laid()).representation()
    known.recognise(morning(SIT)).representation()
    shown = known.recognise(morning()).representation()
    assert shown.story.frame == "Breakfast"
    assert list(statuses(shown.story).values()) == ["not seen", "seen", "seen", "now", "to come"]
    frame = shown.of_role("story")[0]
    assert frame.lineage == ("Breakfast", "Meal", "Story") and frame.slot("left").frame == "BreakfastFinished"
    dishes = {shown.frame(s.frame).grounding.entity for s in frame.slots if s.name.startswith("dishes")}
    assert dishes == {"plate_1", "plate_2", "cup_1"} and frame.slot("people").value == "person 1"
    json.dumps(shown.to_data())
    assert "the story" in str(shown) and "stories" in str(shown)


def test_what_is_asked_for_can_be_the_next_stage():
    known = generator()
    shown = known.understand(InstructionInput("clear the table"), morning()).representation()
    assert (statuses(shown.story)["left"], statuses(shown.story)["cleared"]) == ("now", "asked for")
    shown = known.understand(InstructionInput("bring the cup to the sink"), morning()).representation()
    assert statuses(shown.story)["cleared"] == "to come"  # that is no part of it


def test_an_event_can_be_a_stage():
    glass = {"name": "glass_1", "category": "Glass", "features": {"width": 70, "height": 120, "has_handle": False}}
    surfaces = {"shelf_1": "Shelf", "sink_1": "Sink"}
    data = {"context": "flat 8", "surfaces": surfaces, "views": {"shelf_1": {"things": [glass]}}}
    shown = generator().understand(EventInput("the glass fell off the shelf"), Beliefs.from_data(data))
    story = shown.representation().story
    assert (story.frame, list(statuses(story).values())) == ("Mishap", ["seen", "now", "to come"])


def test_without_anything_going_on_there_is_no_story():
    beliefs = Beliefs(context="flat 7", surfaces={"t": "DiningTable"}, people=[], views={})
    assert generator().recognise(beliefs).representation().story is None


def happening(frame, *dishes, terminal="used_dishes", table="table 1", visit="1"):
    things = tuple(Participant(name=name, kind="Plate") for name in dishes)
    place = (Participant(name=table, kind="DiningTable"),)
    fillers = {terminal: things, f"{terminal}.location": place}
    return Happening(frame=frame, context="flat 7", visit=visit, lasts=True, fillers=fillers)


@pytest.mark.parametrize(
    "before, seen",
    [
        (happening("TableLaid", "a", "b", terminal="clean_dishes"), {"laid", "eating"}),
        (happening("TableLaid", "c", terminal="clean_dishes"), {"eating"}),  # other dishes
        (happening("TableLaid", "a", terminal="clean_dishes", table="table 2"), {"eating"}),
        (happening("MealFinished", "a"), {"eating"}),  # that was the time before
        (happening("MishapHappened", terminal="broken_things"), {"eating"}),
    ],
)
def test_another_time_is_another_story(before, seen):
    matcher = StoryMatcher(knowledge=generator().knowledge, context="flat 7")
    fit = matcher.recognise([before, happening("MealInProgress", "a")]).fit
    assert (fit.kind, set(fit.seen)) == ("Meal", seen)


def test_something_else_may_happen_in_between():
    matcher = StoryMatcher(knowledge=generator().knowledge, context="flat 7")
    mishap = happening("MishapHappened", "x", terminal="broken_things")
    run = [happening("TableLaid", "a", terminal="clean_dishes"), mishap, happening("MealInProgress", "a")]
    assert set(matcher.recognise(run).fit.seen) == {"laid", "eating"}


def test_a_story_says_how_well_it_fits_and_what_else_it_could_be():
    matcher = StoryMatcher(knowledge=generator().knowledge, context="flat 7")
    laid, eaten = happening("TableLaid", "a", terminal="clean_dishes"), happening("MealFinished", "a")
    match = matcher.recognise([laid, eaten])
    assert match.fit.kind == "Meal" and [str(d) for d in match.fit.differences] == ["without eating"]
    assert match.fit.distance > matcher.recognise([laid, happening("MealInProgress", "a"), eaten]).fit.distance
    shown = generator().recognise(morning()).representation().story
    assert 0 < shown.fit <= 1 and any(other.startswith("Meal (") for other in shown.rather_than)


# Learning ------------------------------------------------------------------------------


def test_which_stages_there_are_is_learned():
    known = generator()
    slots = lambda: known.knowledge.slots(known.knowledge.story("Breakfast"), "flat 7")  # noqa: E731
    for day in range(6):
        for beliefs in (laid(visit=f"day {day}"), morning(visit=f"day {day}")):  # nobody is ever seen eating
            known.recognise(beliefs).representation()
    known.learn()
    assert slots()["left"].confidence > 0.9 and slots()["eating"].confidence < 0.7
    assert len(known.knowledge.chronicle) == 12
    assert "observations in flat 7" in explain(known.knowledge, "Breakfast", "flat 7")


def test_looking_twice_is_not_happening_twice():
    known = generator()
    for _ in range(3):
        known.recognise(morning()).representation()
    known.learn()
    assert [h.frame for h in known.knowledge.chronicle] == ["BreakfastFinished"]


PLAN = "bring the bowl to the table, then pour the milk into the bowl"


# Checks and questions ------------------------------------------------------------------


CEREAL = StoryDescription(
    name="MakingCereal",
    summary="A bowl is put on the table and filled.",
    roles=(StoryRole(name="bowl", kind="Bowl"),),
    stages=(
        Stage(name="serving", frame="Placing", confidence=0.9, shares=(Casting(role="bowl", terminal="target"),)),
        Stage(name="filling", frame="Pouring", confidence=0.9, shares=(Casting(role="bowl", terminal="target"),)),
        Stage(name="eaten", frame="BreakfastFinished", confidence=0.8),
    ),
)


@pytest.mark.parametrize(
    "changes, problem",
    [
        ({"name": "Meal"}, "exists already"),
        ({"name": "a meal"}, "CamelCase"),
        ({"parent": "Tale"}, "not a known story"),
        ({"stages": CEREAL.stages[:1]}, "at least two stages"),
        ({"stages": (*CEREAL.stages, CEREAL.stages[0])}, "used twice"),
        ({"roles": ()}, "no role bowl"),
        ({"roles": (StoryRole(name="bowl", kind="Ghost"),)}, "Ghost is not a known class"),
        ({"stages": (dataclasses.replace(CEREAL.stages[0], frame="Flying"), *CEREAL.stages[1:])}, "no known situation"),
        (
            {"stages": (dataclasses.replace(CEREAL.stages[0], shares=(Casting(role="bowl", terminal="lid"),)),) * 2},
            "Placing has no lid",
        ),
        (
            {"parent": "Meal", "stages": (dataclasses.replace(CEREAL.stages[2], name="eating"),)},
            "MealInProgress in Meal",
        ),
    ],
)
def test_wrong_stories_are_noticed(changes, problem):
    knowledge = generator().knowledge
    knowledge.action_or_new("Pouring")
    assert not check_story(knowledge, CEREAL)
    assert problem in " ".join(check_story(knowledge, dataclasses.replace(CEREAL, **changes)))


class Canned(LanguageModel):
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def answer(self, prompt, schema):
        self.prompts.append(str(prompt))
        return self.answers.pop(0)


@dataclasses.dataclass(kw_only=True)
class WithStories(ExampleDescriber):
    """Asks a model about stories only."""

    asked: ModelDescriber

    def describe_story(self, knowledge, run):
        return self.asked.describe_story(knowledge, run)
