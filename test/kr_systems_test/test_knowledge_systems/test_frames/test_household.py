"""Ordinary requests in a household, and what becomes of words that no frame is named after."""

import json
import pathlib

import pytest

from kr_systems.knowledge_systems.frames import (
    Beliefs,
    ExampleDescriber,
    FrameGenerator,
    InOrder,
    InstructionInput,
    InTurn,
    KnowledgeBase,
    LanguageModel,
    Library,
    ModelDescriber,
    PatternReader,
    household,
)
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item, Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError
from kr_systems.knowledge_systems.frames.knowledge.checks import check_actions, check_event
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer
from kr_systems.knowledge_systems.frames.knowledge.wording import Wording, household_words, misspelled
from kr_systems.knowledge_systems.frames.writing.library import HERE, Supplement

WORLD = json.loads((pathlib.Path(__file__).parents[4] / "kr_systems" / "demos" / "frames" / "example_world.json").read_text())


def understand(text, world=WORLD, describer=None, **more):
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=describer or household()), **more)
    return maker.understand(text, Beliefs.from_data(world))


def shown(text, **more):
    return understand(text, **more).representation()


def goals(representation):
    """Each goal with what fills its roles."""
    return [
        (f.kind, {s.name: s.frame for s in f.slots if s.frame and s.name != "robot"})
        for f in (representation.frame(goal) for goal in representation.goals)
    ]


@pytest.mark.parametrize(
    "text, action, roles",
    [
        ("open the fridge", "OpeningFurniture", {"target": "Fridge"}),
        ("open the jam jar", "Opening", {"target": "JamJar"}),
        ("move the chair to the table", "MovingFurniture", {"target": "Chair", "destination": "DiningTable"}),
        ("push the sofa to the window", "MovingFurniture", {"target": "Sofa", "destination": "Window"}),
        ("put the chair next to the bed", "MovingFurniture", {"target": "Chair", "destination": "Bed"}),
        ("bring me the remote control", "HandingOver", {"target": "RemoteControl", "recipient": "Person"}),
        ("could you give the knife to me please", "HandingOver", {"target": "Knife", "recipient": "Person"}),
        ("put the milk into the fridge", "PlacingInside", {"target": "MilkCarton", "destination": "Fridge"}),
        ("take the spoon out of the drawer", "TakingOut", {"target": "Spoon", "origin": "Drawer"}),
        ("put the lid on the pot", "PlacingOnto", {"target": "Lid", "base": "Pot"}),
        ("place the fork next to the plate", "PlacingBeside", {"target": "Fork", "neighbour": "Plate"}),
        ("turn on the stove", "SwitchingOnAppliance", {"target": "Cooktop"}),
        ("turn the light off", "SwitchingOff", {"target": "Lamp"}),
        ("make some coffee", "Brewing", {"target": "Coffee", "machine": "CoffeeMachine"}),
        ("make me a cup of tea", "BrewingTea", {"target": "Tea", "machine": "Kettle"}),
        ("make the bed", "MakingBed", {"target": "Bed"}),
        ("butter the bread", "Spreading", {"substance": "Butter", "target": "Bread"}),
        ("vacuum the living room", "Vacuuming", {"target": "Floor"}),
        ("boil water", "Boiling", {"target": "Water", "container": "Pot", "place": "Cooktop"}),
        ("stack the plates", "Stacking", {"target": "Plate", "base": "Plate (another)"}),
        ("where is the salt", "Searching", {"target": "SaltShaker"}),
        ("load the washing machine", "LoadingLaundry", {"target": "WashingMachine", "load": "Laundry"}),
        ("scoop rice into the bowl", "Scooping", {"substance": "Rice", "target": "Bowl"}),
        ("drain the pasta", "Emptying", {"destination": "Sink"}),
        ("throw the banana into the bin", "Discarding", {"target": "Banana", "destination": "TrashCan"}),
    ],
)
def test_what_is_asked_for_in_a_household_has_a_frame(text, action, roles):
    representation = shown(text)
    assert representation.problem is None and not representation.loose_ends()
    ((kind, filled),) = goals(representation)
    assert kind == action and roles.items() <= filled.items()


@pytest.mark.parametrize(
    "text, event",
    [
        ("the soup boiled over", "BoilingOver"),
        ("the bottle tipped over", "Falling"),
        ("water is dripping from the tap", "Leaking"),
        ("the vase shattered on the floor", "Breaking"),
        ("the toast burnt", "Burning"),
    ],
)
def test_what_happens_in_a_household_has_a_frame(text, event):
    assert [node.kind for node in shown(text).of_role("event")] == [event]


def test_what_is_said_of_a_substance_is_not_lost():
    slot = shown("the milk went bad").frame("Milk").slot("spoiled")
    assert slot.value is True and slot.status == "stated"


def test_a_door_is_opened_before_something_goes_through():
    representation = shown("put the milk into the fridge")
    first = representation.frame("PlacingInside").expectations[0]
    assert first.verdict == "violated" and first.repair == "OpeningFurniture" and first.rests_on == ("Fridge.open",)
    assert representation.frame("OpeningFurniture").serves == "PlacingInside"


def test_a_place_that_is_not_on_the_map_is_shown_as_supposed():
    representation = shown("open the fridge")
    assert representation.frame("Fridge").grounding.entity is None
    assert any("no Fridge on the map" in remark for remark in representation.remarks)


# Words -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "word, frame, having",
    [
        ("Refrigerator", "Fridge", ()),
        ("Knives", "Knife", ()),
        ("RedCup", "Cup", (("colour", "red"),)),
        ("DirtyPlates", "Plate", (("clean", False),)),
        ("GlassOfWater", "Glass", (("filled_with", "Water"),)),
        ("PieceOfCake", "Cake", ()),
        ("TwoEggs", "Egg", (("how_many", 2.0),)),
        ("BathroomFloor", "Floor", ()),
        ("Refridgerator", "Fridge", ()),
        ("Tomatto", "Tomato", ()),
        ("Theremin", "Theremin", ()),
    ],
)
def test_a_word_finds_its_frame(word, frame, having):
    found = Wording(knowledge=KnowledgeBase(describer=Library())).thing(word)
    assert (found.frame, found.having) == (frame, having)


@pytest.mark.parametrize("word", ["Heaping", "Soaking", "Whipping", "Pen", "Cups"])
def test_another_word_is_not_a_slip(word):
    assert misspelled(word, ["Heating", "Shaking", "Wiping", "Pan", "Cup"]) is None


def test_every_other_word_leads_to_a_frame():
    describer, words = Library(), household_words()
    knowledge = KnowledgeBase(describer=describer)
    things = {*describer.kind_names, *(kind.__name__ for kind in knowledge.kinds), "Person"}
    actions = {*describer.written_actions, *(action.__name__ for action in knowledge.actions)}
    assert set(words["things"].values()) <= things and not set(words["things"]) & things
    assert {*words["actions"].values(), *words["particles"].values(), *words["on_the_floor"]} <= actions
    assert {special for rules in words["by_target"].values() for _, special in rules} <= actions
    assert {*words["has_door"], *words["what_is_opened"], *words["products"].values()} <= things
    assert {*words["placing"].values(), *(case["becomes"] for case in words["in_place_of"])} <= actions
    assert {case["kind"] for case in words["in_place_of"] if "kind" in case} <= things


def test_the_answer_says_what_was_taken_for_what():
    (said,) = [word for word in shown("wash the red cup").words if word.said == "RedCup"]
    assert (said.frame, said.having) == ("Cup", {"colour": "red"}) and 0 < said.confidence < 1


def test_what_the_room_calls_a_thing_comes_before_other_words():
    world = WORLD | {"surfaces": WORLD["surfaces"] | {"stove_1": "Stove"}}
    representation = shown("wipe the stove", world=world)
    assert goals(representation)[0][1]["target"] == "Stove" and not representation.words


def cups(**colours):
    things = [{"name": n, "category": "Cup", "features": {"colour": c} if c else {}} for n, c in colours.items()]
    return WORLD | {"views": {"table_1": {"things": things}}}


@pytest.mark.parametrize(
    "colours, entity",
    [
        ({"a": "blue", "b": "red"}, "b"),
        ({"a": None, "b": "red"}, "b"),
        ({"a": "blue", "b": None}, "b"),
        ({"a": "blue", "b": "green"}, None),
    ],
)
def test_attributes_tell_which_one_is_meant(colours, entity):
    cup = shown("wash the red cup", world=cups(**colours)).frame("Cup (red)")
    assert cup.grounding.entity == entity and cup.slot("colour").value == "red"


def test_it_is_said_if_nobody_has_seen_that_it_is_so():
    assert (
        "nobody has seen its colour"
        in shown("wash the red cup", world=cups(a=None)).frame("Cup (red)").grounding.reason
    )


def test_something_that_nobody_can_describe_is_a_sort_of_what_its_name_says():
    knowledge = KnowledgeBase(describer=Library())
    assert knowledge.is_kind_of(knowledge.kind_or_new("FishKnife", Item).__name__, "Knife")
    assert knowledge.is_kind_of(knowledge.kind_or_new("KitchenCloset", Surface).__name__, "Cabinet")
    assert knowledge.kind_or_new("Theremin", Item).__base__ is Item


# Actions that nobody can describe -----------------------------------------------------------


def test_an_unknown_action_on_a_known_thing_says_only_who_takes_part():
    understanding = understand("juggle the apple with the spoon")
    representation = understanding.representation()
    node = representation.frame(representation.goals[0])
    assert node.kind == "Juggling" and node.origin == "borrowed" and not node.steps
    assert goals(representation)[0][1] == {"target": "Apple", "tool": "Spoon"}
    assert any("no frame for Juggling" in remark for remark in representation.remarks)
    assert "Juggling" not in understanding._mind.knowledge.learned_actions, "somebody may describe it later"


def test_an_unknown_action_on_an_unknown_thing_is_a_problem():
    assert "neither" in shown("frobnicate the theremin").problem


# Reading ---------------------------------------------------------------------------------


def test_one_clause_that_makes_no_sense_does_not_spoil_the_rest():
    representation = shown("pick up the cup and don't touch the knife")
    assert representation.problem is None and [kind for kind, _ in goals(representation)] == ["PickingUp"]
    assert any("I left out" in remark and "knife" in remark for remark in representation.remarks)


def test_what_is_not_to_be_done_is_not_done():
    representation = shown("don't touch the knife")
    assert "not to be done" in representation.problem and not representation.goals


def test_several_things_share_a_verb_and_a_place():
    found = goals(shown("put the cup and the bowl on the table"))
    assert [filled["target"] for _, filled in found] == ["Cup", "Bowl"]
    assert {filled["destination"] for _, filled in found} == {"DiningTable"}


def test_the_plate_comes_from_the_table_and_not_the_dishwasher():
    dishwasher = {"surfaces": WORLD["surfaces"] | {"washer": "Dishwasher"}}
    representation = shown("load the dishwasher with the cup from the table", world=WORLD | dishwasher)
    assert representation.frame("Cup").slot("location").frame == "DiningTable"


class Refuses(LanguageModel):
    name = "nobody"

    def answer(self, prompt, schema):
        raise DescriberError("There is nobody here.")


def test_a_second_reader_is_only_asked_if_the_first_cannot_read_something():
    asked = []

    class Second(PatternReader):
        def _read(self, given, vocabulary):
            asked.append(given.text)
            return super()._read(InstructionInput("wipe the table"), vocabulary)

    reader = InTurn(readers=(PatternReader(), Second()))
    assert goals(shown("pick up the cup", reader=reader))[0][0] == "PickingUp" and not asked
    assert goals(shown("somehow", reader=reader))[0][0] == "Wiping" and asked == ["somehow"]


# Who is asked ----------------------------------------------------------------------------


class Knows(Describer):
    """Says what it was asked, and knows other words."""

    origin = "model"

    def __init__(self, **same):
        self.same, self.asked = same, []

    def describe(self, knowledge, name, parent, looks=None):
        self.asked.append(name)
        return ()

    def meaning_of(self, knowledge, word, names):
        self.asked.append(f"what is {word}")
        return self.same.get(word)


def test_nobody_is_asked_about_what_is_in_the_library():
    somebody = Knows()
    shown("put the refrigerator magnet beside the kettle", describer=household(somebody))
    assert "Kettle" not in somebody.asked and "RefrigeratorMagnet" in somebody.asked


def test_a_word_is_asked_about_once_and_kept(tmp_path):
    somebody = Knows(Becher="Glass")
    maker = FrameGenerator(knowledge=KnowledgeBase(describer=household(somebody)))
    for _ in range(2):
        representation = maker.understand("wash the becher", Beliefs.from_data(WORLD)).representation()
        assert goals(representation)[0][1]["target"] == "Glass"
    assert somebody.asked.count("what is Becher") == 1
    maker.knowledge.save(tmp_path / "learned.db")
    assert KnowledgeBase.load(tmp_path / "learned.db", Library()).canonical("Becher") == "Glass"


def test_if_a_model_cannot_answer_the_rest_goes_on():
    representation = shown("put the theremin on the table", describer=household(ModelDescriber(model=Refuses())))
    assert goals(representation) == [("Placing", {"target": "Theremin", "destination": "DiningTable"})]
    assert any("went on without an answer" in remark for remark in representation.remarks)


def test_a_model_has_to_name_a_frame_that_there_is():
    class Guesses(LanguageModel):
        name, prompts = "guesses", []

        def answer(self, prompt, schema):
            self.prompts.append(prompt)
            return {"frame": "Beaker" if len(self.prompts) == 1 else "Cup"}

    model, knowledge = Guesses(), KnowledgeBase(describer=Library())
    assert ModelDescriber(model=model).meaning_of(knowledge, "Becher", ("Cup", "Glass")) == "Cup"
    assert "Beaker is none of the known frames" in str(model.prompts[1])


def test_the_first_who_knows_is_believed():
    both = InOrder(describers=(ExampleDescriber(), Library()))
    knowledge = KnowledgeBase(describer=both)
    assert both.describe(knowledge, "Fridge", Surface)[-1].name == "Fridge" and both.origin == "handwritten"
    with pytest.raises(DescriberError):
        InOrder(describers=(ModelDescriber(model=Refuses()),)).describe(knowledge, "Theremin", Item)


# The library -------------------------------------------------------------------------------


def test_everything_in_the_library_passes_the_checks():
    describer = Library()
    knowledge = KnowledgeBase(describer=describer)
    for name in describer.kind_names:
        above = name
        while not knowledge.knows(above):
            above = describer.parent_of(above)
        knowledge.kind_or_new(name, knowledge.kind(above))  # raises an error if a check fails
        assert (
            knowledge.kind(name).__name__ == name and not knowledge.is_bare(name) or not describer._kinds[name].defaults
        )
    for name in describer.written_actions:
        if not knowledge.knows_action(name):
            chain = describer.describe_action(knowledge, name, None, None)
            assert not check_actions(knowledge, chain, chain[-1].name, None)
            knowledge.action_or_new(name)
    for name, event in describer._events.items():
        assert not check_event(knowledge, event, name)


@pytest.mark.parametrize(
    "text, action, target",
    [
        ("put the wine glasses on the top shelf", "Placing", "WineGlass"),
        ("close the microwave door", "ClosingFurniture", "Microwave"),
        ("lift the lid of the pot", "Uncovering", "Pot"),
        ("clean up the spilled milk", "Wiping", "Floor"),
        ("drop the banana in the trash", "Discarding", "Banana"),
        ("polish the samovar", "WipingClean", "Samovar"),
        ("sweep up the crumbs", "Sweeping", "Floor"),
    ],
)
def test_the_same_can_be_said_in_other_ways(text, action, target):
    ((kind, filled),) = goals(shown(text, world=WORLD | {"surfaces": WORLD["surfaces"] | {"shelf_1": "Shelf"}}))
    assert (kind, filled["target"]) == (action, target)


# %% one place for each fact


def test_nothing_usual_is_said_of_more_than_all_things():
    library, supplement = Library(), Supplement()
    described = [*library._kinds.values(), *supplement._kinds.values()]
    defaults = [each for kind in described for each in kind.defaults.values()]
    defaults += [each for more in supplement._defaults.values() for each in more.values()]
    assert all(each.confidence + sum(chance for _, chance in each.others) <= 1 + 1e-9 for each in defaults)


def test_no_kind_is_described_in_two_files():
    names = [
        kind["name"]
        for name in ("example_things.json", "household_things.json", "model_things.json")
        for kind in json.loads((HERE / name).read_text())["kinds"]
    ]
    assert len(names) == len(set(names))


def test_no_word_leads_away_from_a_frame_of_that_name():
    words = household_words()["things"]
    own = {*Library().kind_names, *Supplement().kind_names}
    assert not [word for word, kind in words.items() if word in own and word != kind]


def test_milk_is_in_the_fridge_at_home_and_on_the_countertop_in_the_examples():
    at_home, example = Library()._kinds["MilkCarton"], ExampleDescriber()._kinds["MilkCarton"]
    assert (at_home.defaults["location"].value, example.defaults["location"].value) == ("Fridge", "Countertop")
    assert at_home.defaults["weight"] == example.defaults["weight"]


def test_carrying_takes_something_in_the_hand_along():
    knowledge = KnowledgeBase(describer=Library())
    carrying = knowledge.action_or_new("Carrying")
    assert [(each.condition, each.otherwise.action) for each in knowledge.expectations(carrying)] == [("target.held == True", "PickingUp")]
    assert [each.action for each in carrying.described_by.steps] == ["Navigating"]
