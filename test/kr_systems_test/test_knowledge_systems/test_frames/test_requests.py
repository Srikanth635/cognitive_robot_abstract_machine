"""Requests as people put them: short titles, chores, and sentences that leave out what goes without saying."""

import pytest

from kr_systems.knowledge_systems.frames import Beliefs, FrameGenerator, KnowledgeBase, household
from kr_systems.knowledge_systems.frames.knowledge.wording import household_words
from kr_systems.knowledge_systems.frames.reading.clauses import Clauses, is_verb
from kr_systems.knowledge_systems.frames.reading.phrasing import infinitive
from kr_systems.knowledge_systems.frames.writing.library import Library

THINGS = ("Knife", "Pan", "Spoon", "Bowl", "Apple", "Sugar", "Shoe", "Cup")


def understood(text, beliefs=None):
    return FrameGenerator(knowledge=KnowledgeBase(describer=household())).understand(text, beliefs).representation()


def goals(representation):
    """Each goal with what fills its roles."""
    return [
        (f.kind, {s.name: s.frame for s in f.slots if s.frame and s.name != "robot"})
        for f in (representation.frame(goal) for goal in representation.goals)
    ]


@pytest.mark.parametrize(
    "sentence, clauses",
    [
        ("put the pan and knife in the sink", ["put the pan in the sink", "put knife in the sink"]),
        ("bring me a cup and a spoon", ["bring me a cup", "bring me a spoon"]),
        ("put on coat and shoes", ["put on coat", "put on shoes"]),
        ("heat and chill an apple", ["heat an apple", "chill an apple"]),
        ("cook the apple and place in the bowl", ["cook the apple", "place it in the bowl"]),
        ("clean a spoon to put it in the bowl", ["clean a spoon", "put it in the bowl"]),
        ("move a cup and a roll of paper to the sink", ["move a cup to the sink", "move a roll of paper to the sink"]),
        ("carry a cup while turning on a lamp", ["carry a cup", "turning on a lamp"]),
        ("pick up the cup and do not touch the knife", ["pick up the cup", "do not touch the knife"]),
        ("wash the cup and frobnicate", ["wash the cup", "frobnicate"]),
    ],
)
def test_every_clause_gets_back_its_verb_and_its_thing(sentence, clauses):
    assert Clauses(things=THINGS).of(sentence) == clauses


@pytest.mark.parametrize(
    "sentence, clause, aside",
    [
        ("put a mug with a pen in it on the desk", "put a mug on the desk", "with a pen in it"),
        ("wash the cup that you found in the sink", "wash the cup", "that you found in the sink"),
        ("put a glass containing a knife on the table", "put a glass on the table", "containing a knife"),
        ("cut the apple into small pieces", "cut the apple", "into small pieces"),
        ("wash the cups after breakfast", "wash the cups", "after breakfast"),
    ],
)
def test_what_is_said_besides_is_set_aside_and_not_lost(sentence, clause, aside):
    apart = Clauses(things=THINGS)
    assert apart.of(sentence) == [clause] and apart.set_aside == [aside]


def test_an_aside_is_mentioned_in_the_answer():
    representation = understood("put a mug with a pen in it on the desk")
    assert goals(representation) == [("Placing", {"target": "Mug", "destination": "Desk"})]
    assert any("'with a pen in it'" in remark for remark in representation.remarks)


def test_every_action_of_the_library_is_a_verb():
    one_word = [name for name in Library().written_actions if sum(letter.isupper() for letter in name) == 1]
    assert one_word and all(is_verb(infinitive(name.lower())) for name in one_word)
    assert not set(household_words()["verbs"]) & Library().written_actions.keys()
    assert is_verb("wipe") and is_verb("read") and not is_verb("spoon")


@pytest.mark.parametrize(
    "text, action, roles",
    [
        ("Read book", "Reading", {"target": "Book"}),
        ("Watch TV", "Watching", {"target": "Television"}),
        ("Take off shoes", "TakingOffClothes", {"target": "Shoe"}),
        ("Put on coat", "PuttingOn", {"target": "Clothing"}),
        ("Lock door", "Locking", {"target": "Door", "tool": "Key"}),
        ("Wash clothes", "Laundering", {"target": "Clothing", "place": "WashingMachine"}),
        ("Wash hands", "WashingBody", {"target": "BodyPart"}),
        ("light candles", "Igniting", {"target": "Candle"}),
        ("Light the lamp", "SwitchingOn", {"target": "Lamp"}),
        ("dry hair", "DryingBody", {"target": "BodyPart", "tool": "Towel"}),
        ("cleaning bathrooms", "TidyRoom", {}),
        ("adding chemicals to hot tub", "Placing", {"target": "Chemical", "destination": "Bathtub"}),
        ("lighting fireplace", "Igniting", {"target": "Fireplace"}),
        ("put the kettle on", "SwitchingOn", {"target": "Kettle"}),
        ("make soup", "Heating", {"target": "Soup", "container": "Pot"}),
        ("make pumpkin pie spice", "Making", {"target": "PumpkinPieSpice"}),
        ("make iced chocolate", "Making", {"target": "IcedChocolate"}),
        ("changing light bulbs", "Replacing", {"target": "Lamp"}),
        ("cleaning coffee maker", "WipingClean", {"target": "CoffeeMachine"}),
        ("packing books into car", "Packing", {"target": "Book", "container": "Car"}),
        ("Look in refrigerator", "LookingInto", {"target": "Fridge"}),
        ("Examine the book by the light of the lamp.", "InspectingInLight", {"target": "Book", "light": "Lamp"}),
        ("dispose of paper", "Discarding", {"target": "Paper", "destination": "TrashCan"}),
        ("I need to wash the cup", "Washing", {"target": "Cup"}),
        ("To chill a slice of bread", "PlacingInside", {"target": "Bread", "destination": "Fridge"}),
        ("Put a warmed plate on the round table", "Placing", {"target": "Plate (hot)", "destination": "DiningTable"}),
        ("Move the cup from the top shelf to the edge of the desk", "Placing", {"target": "Cup", "destination": "Desk"}),
        ("put the spoon in the drawer under the sink", "PlacingInside", {"target": "Spoon", "destination": "Drawer"}),
        ("move the pencil in a mug to the desk", "Placing", {"target": "Pen", "destination": "Desk"}),
    ],
)
def test_requests_as_people_put_them(text, action, roles):
    representation = understood(text)
    assert representation.problem is None
    ((kind, filled),) = goals(representation)
    assert kind == action and roles.items() <= filled.items()


@pytest.mark.parametrize(
    "text, said",
    [
        ("Eat", "Nobody said what 'eat' is about"),
        ("Cutting", "Nobody said what 'cut' is about"),
        ("Get ready to leave", "ready"),
        ("Put on glasses", "PuttingOn"),  # none to drink from
        ("laying paving stones", "where to put"),
        ("Put down bags", "where to put"),
        ("place houseplants around your home", "where to put"),
        ("setting up living room for guest", "a whole LivingRoom"),
        ("setting up for an event", "I do not understand"),
        ("Keep an eye on the stove as something is cooking", "I do not know what is meant"),
        ("Do taxes", "neither"),
    ],
)
def test_it_says_that_it_does_not_know_instead_of_guessing(text, said):
    representation = understood(text)
    assert said in representation.problem and not representation.goals


def test_what_is_usual_may_not_suit_an_unknown_thing():
    representation = understood("wash the motorcycle")
    assert goals(representation)[0][0] == "Washing"
    assert any("do not know what a Motorcycle is" in remark for remark in representation.remarks)
    assert not any("do not know what" in remark for remark in understood("wash the cup").remarks)


def test_an_unknown_place_is_only_taken_over_if_nobody_has_seen_the_room():
    assert goals(understood("put the cup in the car")) == [("Placing", {"target": "Cup", "destination": "Car"})]
    seen = Beliefs.from_data({"context": "flat 7", "surfaces": {"table_1": "Table", "sink_1": "Sink"}})
    assert "There is no Car here" in understood("put the cup in the car", seen).problem


def test_an_unknown_word_stays_what_it_was_taken_for_first():
    representation = understood("put the cup into the gizmo. wash the gizmo")
    assert [kind for kind, _ in goals(representation)] == ["Placing"]
    assert any("gizmo" in remark.lower() and "left out" in remark for remark in representation.remarks)


def test_another_word_that_there_is_is_no_slip():
    assert "Filing" in understood("file documents").problem  # and not filling them with water
    assert not any(word.frame == "TrashCan" for word in understood("sort the boxes in the garage").words)


@pytest.mark.parametrize("name", list(household().written_actions))
def test_every_action_can_be_used_by_itself(name):
    knowledge = KnowledgeBase(describer=household())
    knowledge.action_or_new(name)  # raises an error if it needs something that only another action brings
    assert knowledge.knows_action(name)


def test_a_place_can_be_a_sort_of_a_known_one():
    representation = understood("put the cup on the corner shelf")
    assert goals(representation)[0][1]["destination"] == "Shelf"
