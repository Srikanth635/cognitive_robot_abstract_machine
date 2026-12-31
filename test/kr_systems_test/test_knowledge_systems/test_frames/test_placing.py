"""Every frame hangs under the closest family there is, says only what sets it apart, and is linked to others."""

import dataclasses

import pytest
from .test_procedures import StandIn

from kr_systems.knowledge_systems.frames import KnowledgeBase, ModelDescriber, household, learn_library
from kr_systems.knowledge_systems.frames.frame_classes.entities import ENTITIES, Item, Substance, Surface
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError
from kr_systems.knowledge_systems.frames.frame_classes.parts import Part
from kr_systems.knowledge_systems.frames.knowledge.checks import check_kinds
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Default, Description, Origin
from kr_systems.knowledge_systems.frames.knowledge.placing import (
    SWEEPING,
    closer_family,
    is_a_family,
    misplaced,
    only_what_differs,
    what_it_is_called,
)
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.writing.library import Library, Supplement


@pytest.fixture(scope="module")
def knowledge():
    known = KnowledgeBase(describer=household())
    learn_library(known)
    return known


@pytest.fixture(scope="module")
def without_background():
    """Only what is written down for each kind, without what is said besides of the classes in Python."""
    known = KnowledgeBase(describer=household())
    for name in ON_FILE:
        above = name
        while not known.knows(above):
            above = known.describer.parent_of(above)
        known.kind_or_new(name, known.kind(above))
    return known


ON_FILE = {**Supplement()._kinds, **Library()._kinds}


def families_of(name):
    """Itself and everything above it, as it is on file."""
    found = [name]
    while found[-1] in ON_FILE:
        found.append(ON_FILE[found[-1]].parent)
    above = next(kind for kind in (*ENTITIES, Part) if kind.__name__ == found[-1])
    return found + [kind.__name__ for kind in above.lineage()[1:]]


def new(name, parent, summary="Something.", **more):
    return Description(name=name, parent=parent, summary=summary, origin=Origin.MODEL, **more)


# The library ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ON_FILE)
def test_nothing_in_the_library_is_misplaced(knowledge, name):
    assert misplaced(knowledge, (ON_FILE[name],)) == []


@pytest.mark.parametrize("name", ON_FILE)
def test_nothing_in_the_library_is_said_twice(without_background, name):
    said = ON_FILE[name]
    assert only_what_differs(without_background, said) == said


@pytest.mark.parametrize("name", ON_FILE)
def test_it_can_be_described_before_its_families_are_known(name):
    known = KnowledgeBase(describer=household())
    sort = next(s for s in (Item, Surface, Substance, Part) if s.__name__ in families_of(name))
    kind = known.kind_or_new(name, sort)
    assert known.origin(kind) in (Origin.HANDWRITTEN, Origin.MODEL)
    assert [each.__name__ for each in kind.lineage()] == families_of(name)


def test_what_stands_alone_or_has_a_misleading_name_says_why():
    """A reason that is not needed would hide a mistake later."""
    known = KnowledgeBase(describer=household())
    learn_library(known)
    needless = [
        name
        for name, said in ON_FILE.items()
        if said.why_here and not misplaced(known, (dataclasses.replace(said, why_here=""),))
    ]
    assert set(needless) <= {"Soup", "Sauce", "Lid", "Tray"}  # families only together with what a model has added


@pytest.mark.parametrize(
    "name, families",
    [
        ("WineBottle", ["Bottle", "StorageVessel", "Vessel", "Item"]),
        ("JamJar", ["Jar", "StorageVessel", "Vessel", "Item"]),
        ("MilkCarton", ["Carton", "StorageVessel", "Vessel", "Item"]),
        ("PaperCup", ["Cup", "Vessel", "Item"]),
        ("Toaster", ["ElectricDevice", "Item"]),
        ("DiningTable", ["Table", "Furniture", "Surface"]),
        ("Ketchup", ["Condiment", "Seasoning", "Substance"]),
    ],
)
def test_a_thing_is_in_its_families(knowledge, name, families):
    assert [kind.__name__ for kind in knowledge.kind(name).lineage()][1:-1] == families


def test_very_general_kinds_are_divided_into_families(knowledge):
    """Hardly anything hangs right under them, and what does says why."""
    alone = [
        kind.__name__
        for kind in knowledge.kinds
        if kind.__base__.__name__ in SWEEPING and not is_a_family(knowledge, kind.__name__)
    ]
    written = {name for name in alone if name in ON_FILE}
    assert all(ON_FILE[name].why_here for name in written)
    assert set(alone) - written <= {"Plate", "CutleryTray", "Person", "Robot"}


def test_what_belongs_to_a_household_is_linked(knowledge):
    """Every single thing says where it is kept, and every substance what it is kept in."""
    leaves = [kind for kind in knowledge.kinds if not is_a_family(knowledge, kind.__name__)]
    for kind in leaves:
        slot = "location" if issubclass(kind, Item) else "kept_in" if issubclass(kind, Substance) else None
        if slot and kind.__name__ != "BodyPart":  # that is where the person is
            assert knowledge.slots(kind)[slot].typical, kind.__name__


# New frames ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, parent, summary, family",
    [
        ("BeerBottle", "Vessel", "It holds beer.", "Bottle"),
        ("BeerBottle", "Cookware", "It holds beer.", "Bottle"),  # not only what is too general
        ("Samovar", "Vessel", "A large kettle that stands on the table.", "Kettle"),
        ("Colander", "Item", "It lets water run off.", "Strainer"),
        ("CoffeeTin", "Vessel", "A small can for ground coffee.", "Can"),
        ("GardenChair", "Surface", "It stands on the terrace.", "Chair"),
    ],
)
def test_a_closer_family_is_named(knowledge, name, parent, summary, family):
    description = new(name, parent, summary)
    assert closer_family(knowledge, (description,))[0] == family
    [problem] = misplaced(knowledge, (description,))
    assert f"belongs under {family} and not under {parent}" in problem and "why_here" in problem
    assert misplaced(knowledge, (dataclasses.replace(description, parent=family),)) == []


@pytest.mark.parametrize(
    "name, parent",
    [
        ("BottleOpener", "KitchenUtensil"),  # it opens bottles
        ("WineBottle", "Bottle"),
        ("DrinkingStraw", "Disposable"),
        ("ToyBasket", "Receptacle"),  # a place, and no basket that is carried
    ],
)
def test_what_is_in_the_right_place_stays_there(knowledge, name, parent):
    assert misplaced(knowledge, (new(name, parent, "A thing with a bottle, a basket and a cup."),)) == []


def test_nothing_new_hangs_right_under_a_very_general_kind(knowledge):
    [problem] = misplaced(knowledge, (new("Umbrella", "Item", "It keeps the rain off."),))
    assert "Umbrella is put right under Item" in problem and "Textile" in problem and "Tray" in problem
    reasoned = new("Umbrella", "Item", "It keeps the rain off.", why_here="Nothing else is for the rain.")
    assert misplaced(knowledge, (reasoned,)) == []


def test_a_missing_family_can_be_added(knowledge):
    family = new("RainGear", "Item", "What people take along when it rains.")
    assert check_kinds(knowledge, (family, new("Umbrella", "RainGear", "It keeps rain off.")), "Umbrella", Item) == []


def test_who_only_guesses_is_not_held_to_it(knowledge):
    assert misplaced(knowledge, (dataclasses.replace(new("Umbrella", "Item"), origin=Origin.BORROWED),)) == []


@pytest.mark.parametrize(
    "summary, noun",
    [
        ("A tall carton of milk.", "TallCarton"),
        ("The board below a window.", "Board"),
        ("Minced meat in a skin.", "MincedMeat"),
        ("An open basket, for clothes.", "OpenBasket"),
        ("", ""),
    ],
)
def test_the_noun_of_a_definition(summary, noun):
    assert what_it_is_called(summary) == noun


def test_a_new_frame_keeps_only_what_sets_it_apart():
    known = KnowledgeBase(describer=household())
    bottle = known.slots(known.kind_or_new("Bottle", Item))
    same = Default(value=bottle["material"].typical, confidence=bottle["material"].confidence)
    other = Default(value=0.6, confidence=0.6, least=0.4, most=0.9)
    said = new("BeerBottle", "Bottle", serves=("storing",), defaults={"material": same, "weight": other})
    known.learn_kind(said)
    kept = known.learned_kinds["BeerBottle"]
    assert set(kept.defaults) == {"weight"} and kept.serves == ()
    slots = known.slots(known.kind("BeerBottle"))
    assert slots["material"].typical == same.value and slots["weight"].typical == 0.6
    assert known.purposes(known.kind("BeerBottle")) == ("storing",)


# A model ------------------------------------------------------------------------------------------------


def frame_of(parent, **more):
    empty = {"between": None, "defaults": [], "serves": [], "parts": [], "traits": []}
    return {"parent": parent, "summary": "It holds beer.", **empty, **more}


class SecondThoughts(LanguageModel):
    """Answers the same question in another way each time, and remembers how it was put."""

    name = "a stand-in"

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def answer(self, prompt, schema):
        self.prompts.append(str(prompt))
        if not self.answers:
            raise DescriberError("There is nothing more to say.")
        return self.answers.pop(0)


def test_a_model_is_told_the_closer_family():
    model = SecondThoughts(frame_of("Vessel"), frame_of("Bottle"))
    known = KnowledgeBase(describer=household(ModelDescriber(model=model)))
    known.kind_or_new("Bottle", Item)
    beer = known.kind_or_new("BeerBottle", Item)
    assert beer.__base__.__name__ == "Bottle" and known.origin(beer) is Origin.MODEL
    assert "belongs under Bottle and not under Vessel" in model.prompts[1]
    assert len(model.prompts) == 2  # to look through the library is no reason to ask anything


def test_a_model_chooses_among_all_families_on_file():
    """Even if nothing of them was met before."""
    model = SecondThoughts(frame_of("ReadingMatter"))
    known = KnowledgeBase(describer=household())
    describer = ModelDescriber(model=model)
    [description] = describer.describe(known, "Comic", Item)
    assert description.parent == "ReadingMatter"
    assert all(f"- {family} (" in model.prompts[0] for family in ("Textile", "ElectricDevice", "StorageVessel"))


def test_a_reason_of_a_model_is_kept():
    model = SecondThoughts(frame_of("Item", why_here="Nothing else is for the rain."))
    [description] = ModelDescriber(model=model).describe(KnowledgeBase(describer=household()), "Umbrella", Item)
    assert description.why_here == "Nothing else is for the rain."


def test_the_same_holds_for_a_frame_that_a_query_needed(knowledge):
    from kr_systems.knowledge_systems.frames.asking.frames import Frames

    model = StandIn(
        FamilyContract__BeerBottle={"parent": "Bottle", "summary": "It holds beer.", "between": None, "like": None, "difference": ""},
        BuildContract__BeerBottle={"usual": {slot: None for slot in ("location", "width", "height", "weight", "material", "length", "capacity")}},
        ShapeContract__BeerBottle={
            "usual": {
                "has_handle": {"value": False, "confidence": 0.95, "because": "", "others": []},
                "form": None,
                "open_at": {"value": "top", "confidence": 0.95, "because": "", "others": []},
            },
            "parts": [],
        },
    )
    frames = Frames()
    with frames.asking(model):
        beer = frames.frame("BeerBottle")
    assert beer.is_a("Bottle") and beer.is_a("StorageVessel") and beer.purposes == ("storing",)


def test_a_place_is_put_among_the_places(knowledge):
    [problem] = misplaced(knowledge, (new("Aquarium", "Surface", "Fish live in it."),))
    assert "Furniture" in problem and "Textile" not in problem
    assert check_kinds(knowledge, (new("Bench", "Furniture", "A long seat."),), "Bench", Surface) == []
