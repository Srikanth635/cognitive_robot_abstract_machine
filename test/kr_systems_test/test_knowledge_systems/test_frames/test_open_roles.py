"""Actions that are asked for in the terms of the frames, with roles left open.  No words are read here."""

import dataclasses

import pytest

from kr_systems.knowledge_systems.frames import ActionInput, Beliefs, Filler, FrameGenerator, KnowledgeBase, Look, Sighting, household
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import ContractError

THINGS = {"milk_carton": "MilkCarton", "wine_bottle": "WineBottle", "mug_1": "Mug", "mug_2": "Mug"}


def kitchen(held=None, empty=(), **things) -> Beliefs:
    on_counter = [
        Sighting(name=name, category=kind, state={"empty": True} if name in empty else {})
        for name, kind in (THINGS | things).items()
        if name != held
    ]
    return Beliefs(
        context="kitchen",
        surfaces={"table_1": "Table", "counter_1": "Countertop", "shelf_1": "Shelf"},
        robot_at="table_1",
        held=Sighting(name=held, category=THINGS[held]) if held else None,
        views={
            "table_1": Look(things=[Sighting(name="bowl_1", category="Bowl")]),
            "counter_1": Look(things=on_counter),
            "shelf_1": Look(things=[]),
        },
    )


def ask(beliefs=None, action="Pouring", candidates=None, **roles):
    fillers = {role: Filler(entity=said) if "_" in said else Filler(kind=said) for role, said in roles.items()}
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=household()))
    given = ActionInput(action=action, roles=fillers, candidates=candidates or {})
    return generator.understand(given, beliefs or kitchen()).representation()


def choice(shown, role):
    return next(choice for choice in shown.choices if choice.role == role)


def fits(shown, role):
    return {candidate.entity: candidate.fit for candidate in choice(shown, role).candidates}


def test_what_is_poured_comes_from_what_it_is_kept_in():
    shown = ask(substance="Milk", target="bowl_1")
    source = choice(shown, "source")
    assert (source.chosen, source.is_settled) == ("milk_carton", True)
    pouring = shown.frame(shown.goals[0])
    assert pouring.slot("source").status == "default" and pouring.slot("target").status == "given"
    assert shown.frame(pouring.slot("source").frame).grounding.entity == "milk_carton"
    assert pouring.slot("amount").span == (50.0, 400.0)


def test_without_the_substance_all_that_usually_holds_something_would_do():
    shown = ask(target="bowl_1")
    source = choice(shown, "source")
    assert not source.is_settled
    assert {c.entity for c in source.candidates if c.fit == "usual"} == {"milk_carton", "wine_bottle"}
    assert shown.frame(shown.goals[0]).slot("source").confidence < 0.5


def test_the_source_tells_what_is_poured():
    shown = ask(source="wine_bottle", target="bowl_1")
    assert choice(shown, "substance").usual == ("Wine",)


def test_only_the_given_candidates_count_and_each_says_why_not():
    shown = ask(
        target="bowl_1", substance="Milk", candidates={"source": ("bowl_1", "wine_bottle", "mug_1", "milk_carton")}
    )
    assert fits(shown, "source") == {
        "milk_carton": "usual", "mug_1": "possible", "bowl_1": "unlikely", "wine_bottle": "unlikely",
    }  # fmt: skip
    assert next(iter(fits(shown, "source"))) == "milk_carton"
    assert all(c.because for c in choice(shown, "source").candidates if c.fit != "possible")


def test_an_empty_carton_is_nothing_to_pour_from():
    shown = ask(kitchen(empty=("milk_carton",)), target="bowl_1", source="mug_1")
    assert not shown.problem
    shown = ask(kitchen(empty=("milk_carton",)), target="bowl_1", substance="Milk")
    assert choice(shown, "source").chosen is None


def test_what_is_not_there_is_named_and_not_replaced():
    shown = ask(substance="Juice", target="bowl_1")
    source = choice(shown, "source")
    assert source.chosen is None and source.usual == ("JuiceCarton",)
    assert not shown.problem
    shown = ask(action="Wiping", target="table_1")
    assert choice(shown, "tool").usual == ("Sponge",) and choice(shown, "tool").chosen is None


def test_things_go_where_they_are_usually_kept():
    shown = ask(action="Placing", target="mug_1")
    assert choice(shown, "destination").chosen == "shelf_1"


def two_of_each() -> Beliefs:
    seen = Look(things=[Sighting(name="milk_carton", category="MilkCarton")])
    surfaces = {"counter_1": "Countertop", "counter_2": "Countertop", "shelf_1": "Shelf", "shelf_2": "Shelf"}
    return Beliefs(context="kitchen", surfaces=surfaces, robot_at="counter_1", views={"counter_1": seen})


@pytest.mark.parametrize("robot_at", ["counter_1", "shelf_1", "shelf_2"])
def test_between_equally_usual_places_nothing_is_chosen(robot_at):
    kitchen_now = dataclasses.replace(two_of_each(), robot_at=robot_at)
    shown = ask(kitchen_now, action="Placing", target="Mug")
    place = choice(shown, "destination")
    assert place.chosen is None and not place.is_settled
    assert set(place.equally_usual) == {"shelf_1", "shelf_2"}
    assert place.in_words.endswith("are equally usual")
    rank = {candidate.entity: candidate.rank for candidate in place.candidates}
    assert rank["shelf_1"] == rank["shelf_2"] == 0
    assert all(rank[name] > 0 for name in rank if name.startswith("counter"))
    grounding = shown.frame(shown.frame(shown.goals[0]).slot("destination").frame).grounding
    assert grounding.certainty == "open"
    assert not any("I would take" in question for question in shown.questions)


def test_a_cooktop_in_one_of_two_countertops_is_said_and_decides_nothing():
    surfaces = {"counter_1": "Countertop", "cooktop_1": "Cooktop", "counter_2": "Countertop"}
    beliefs = Beliefs(context="kitchen", surfaces=surfaces, inside={"cooktop_1": "counter_1"})
    place = choice(ask(beliefs, action="Placing", target="MilkCarton"), "destination")
    assert place.chosen is None and set(place.equally_usual) == {"counter_1", "counter_2"}
    because = {candidate.entity: candidate.because for candidate in place.candidates}
    assert "it has a Cooktop" in because["counter_1"] and "it has a Cooktop" not in because["counter_2"]


def test_the_one_most_usual_place_is_still_named():
    place = choice(ask(action="Placing", target="mug_1"), "destination")
    assert place.chosen == "shelf_1" and not place.equally_usual


def test_what_is_in_the_hand_is_put_down():
    shown = ask(kitchen(held="mug_1"), action="Placing", destination="table_1")
    assert choice(shown, "target").chosen == "mug_1" and choice(shown, "target").is_settled


@pytest.mark.parametrize("kind", ["Milk", "Cereal"])
def test_what_can_be_put_down_from_a_counter_can_be_put_down_from_the_hand(kind):
    """Both are substances unless they were seen as things, and being held is being seen."""

    def places(is_held: bool) -> list[str]:
        thing = Sighting(name="thing_1", category=kind)
        views = {"counter_1": Look(things=[] if is_held else [thing]), "fridge_1": Look(things=[])}
        surfaces = {"counter_1": "Countertop", "fridge_1": "Fridge"}
        held = thing if is_held else None
        beliefs = Beliefs(context="kitchen", surfaces=surfaces, robot_at="counter_1", held=held, views=views)
        return [c.entity for c in choice(ask(beliefs, action="Placing", target="thing_1"), "destination").candidates]

    assert places(is_held=True) == places(is_held=False) != []


def test_two_of_a_kind_are_kept_apart():
    shown = ask(source="mug_1", target="mug_2")
    pouring = shown.frame(shown.goals[0])
    entities = [shown.frame(pouring.slot(role).frame).grounding.entity for role in ("source", "target")]
    assert entities == ["mug_1", "mug_2"]


@pytest.mark.parametrize("action", ["PickingUp", "Navigating"])
def test_nothing_is_guessed_if_nothing_is_usual(action):
    shown = ask(action=action)
    assert shown.problem and not shown.goals
    assert len(choice(shown, "target").candidates) > 1 and choice(shown, "target").chosen is None


def test_the_last_candidate_is_taken():
    assert choice(ask(action="PickingUp", candidates={"target": ("mug_2",)}), "target").chosen == "mug_2"


def test_what_is_wrong_is_said():
    assert "no role called lid" in ask(target="bowl_1", lid="Lid").problem
    assert "no cup_9" in ask(target="cup_9").problem
    assert "has to be a Vessel" in ask(target="table_1").problem
    assert "no frame" in ask(action="Juggling", target="bowl_1").problem
    assert "general one" in ask(action="Transferring", target="bowl_1").problem


def test_an_open_role_is_shown_in_words_and_as_data():
    shown = ask(substance="Milk", target="bowl_1")
    assert "source: milk_carton" in str(shown)
    assert shown.to_data()["choices"][0]["role"] == "source"
    assert not shown.loose_ends()


def put_away(kind: str, *surfaces: str) -> list[str]:
    """The kinds of the places that would do, the best first."""
    names = {name.lower(): name for name in ("Table", *surfaces)}
    views = {name: Look(things=[]) for name in names} | {"table": Look(things=[Sighting(name="it_1", category=kind)])}
    beliefs = Beliefs(context="kitchen", surfaces=names, robot_at="table", held=None, views=views)
    shown = ask(beliefs, action="Placing", target="it_1")
    return [candidate.kind for candidate in choice(shown, "destination").candidates]


def test_the_most_usual_place_comes_first_in_whatever_order_they_are_seen():
    assert put_away("Strawberry", "Countertop", "Fridge") == ["Fridge", "Countertop"]
    assert put_away("Strawberry", "Fridge", "Countertop") == ["Fridge", "Countertop"]


def test_a_plain_cupboard_comes_before_a_cold_one_for_what_is_kept_in_a_cabinet():
    assert put_away("PouringCup", "Fridge", "Cupboard")[0] == "Cupboard"


def test_a_place_that_no_person_wrote_down_is_asked_for():
    assert put_away("Knife", "Fridge", "Drawer") == ["Drawer"]


def test_what_is_named_after_a_substance_holds_it_whatever_that_is_usually_kept_in():
    shown = ask(kitchen(mustard_1="MustardBottle", jar_1="Bottle"), substance="Mustard", target="bowl_1")
    assert choice(shown, "source").chosen == "mustard_1"


def test_if_no_usual_place_is_there_the_next_best_is_suggested_and_said_to_be_that():
    names = {"table": "Table", "fridge": "Fridge", "cupboard": "Cupboard"}
    views = {"fridge": Look(things=[]), "cupboard": Look(things=[])}
    views["table"] = Look(things=[Sighting(name="mug_1", category="Mug")])
    shown = ask(Beliefs(context="kitchen", surfaces=names, robot_at="table", views=views), "Placing", target="mug_1")
    place = choice(shown, "destination")
    assert (place.usual, place.chosen, place.is_settled) == (("Shelf",), "cupboard", False)
    assert place.candidates[0].fit == "instead" and place.candidates[0].because == ("there is no Shelf",)
    assert shown.frame(shown.goals[0]).slot("destination").confidence < 1


def test_any_jar_will_do_if_there_is_no_jam_jar():
    shown = ask(kitchen(jar_1="Jar", soap_1="SoapBottle"), substance="Jam", target="bowl_1")
    assert fits(shown, "source") == {"jar_1": "instead"}


def test_nothing_is_poured_from_what_usually_holds_something_else():
    shown = ask(kitchen(soap_1="SoapBottle", bottle_1="Bottle"), substance="Vinegar", target="bowl_1")
    assert fits(shown, "source") == {"bottle_1": "usual"}
    shown = ask(kitchen(soap_1="SoapBottle"), substance="Vinegar", target="bowl_1")
    assert choice(shown, "source").chosen is None


def test_milk_goes_into_the_fridge():
    assert put_away("MilkCarton", "Countertop", "Fridge") == ["Fridge", "Countertop"]


def put_away_among(kind: str, inside: dict[str, str], **surfaces: str) -> dict[str, str]:
    """The places that would do, the best first, if some of them are parts of others."""
    views = {name: Look(things=[]) for name in surfaces} | {
        "start": Look(things=[Sighting(name="it_1", category=kind)])
    }
    surfaces = {"start": "Sofa"} | surfaces
    beliefs = Beliefs(context="kitchen", surfaces=surfaces, inside=inside, robot_at="start", views=views)
    return fits(ask(beliefs, action="Placing", target="it_1"), "destination")


def test_forks_do_not_go_into_the_drawer_of_the_fridge():
    drawers = {"cold": "Drawer", "plain": "Drawer", "fridge": "Fridge"}
    assert list(put_away_among("Fork", {"cold": "fridge"}, **drawers)) == ["plain"]
    assert "cold" not in put_away_among("Fork", {"cold": "Fridge"}, cold="Drawer"), "even if there is no other"


def test_a_shelf_in_the_cupboard_comes_before_one_below_a_table():
    shelves = {"low": "Shelf", "high": "Shelf", "table": "Table", "cupboard": "Cupboard"}
    places = list(put_away_among("Mug", {"low": "table", "high": "cupboard"}, **shelves))
    assert places.index("high") < places.index("low")


def test_what_is_in_the_fridge_is_the_fridge_and_no_other_place():
    beliefs = {"cold": "Drawer", "fridge": "Fridge", "counter": "Countertop"}
    assert list(put_away_among("Egg", {"cold": "fridge"}, **beliefs)) == ["fridge", "cold"]


def test_a_drawer_below_a_countertop_is_not_on_it():
    assert "under" not in put_away_among("Kettle", {"under": "top"}, top="Countertop", under="Drawer")


def test_a_cupboard_with_an_oven_in_it_comes_after_one_without():
    kitchen = {"tower": "Cupboard", "oven": "Oven", "plain": "Cupboard"}
    assert list(put_away_among("PouringCup", {"oven": "tower"}, **kitchen)) == ["plain", "tower"]


def test_wine_does_not_come_from_a_spray_bottle():
    shown = ask(kitchen(spray_1="SprayBottle"), substance="Vinegar", target="bowl_1")
    assert choice(shown, "source").chosen is None


def test_only_what_is_in_the_map_can_be_a_part():
    with pytest.raises(ContractError, match="no surface shelf_9"):
        Beliefs(context="kitchen", surfaces={"table_1": "Table"}, inside={"shelf_9": "table_1"})


def poured(substance: str, *vessels: str) -> dict[str, str]:
    """The vessels that a substance would be poured from, the best first."""
    things = [Sighting(name=f"{kind.lower()}_1", category=kind) for kind in vessels]
    views = {"counter_1": Look(things=[Sighting(name="bowl_1", category="Bowl"), *things])}
    beliefs = Beliefs(context="kitchen", surfaces={"counter_1": "Countertop"}, robot_at="counter_1", views=views)
    return fits(ask(beliefs, substance=substance, target="bowl_1"), "source")


@pytest.mark.parametrize(
    "substance, vessels, best",
    [
        ("Tea", ("Mug", "Kettle"), "kettle_1"),
        ("Wine", ("Jug", "Carafe"), "carafe_1"),
        ("Milk", ("Vase", "Jug"), "jug_1"),
        ("Juice", ("Carafe", "Vase"), "carafe_1"),
    ],
)
def test_without_its_usual_vessel_a_substance_comes_from_the_second_best(substance, vessels, best):
    found = poured(substance, *vessels)
    assert next(iter(found)) == best and found[best] == "instead" and "vase_1" not in found


def test_nothing_changes_if_the_usual_vessel_is_there():
    assert poured("Wine", "Carafe", "WineBottle") == {"winebottle_1": "usual"}


def test_only_what_cleans_comes_from_a_vessel_for_cleaning():
    assert "spraybottle_1" not in poured("Vinegar", "SprayBottle", "Jug")
    assert "soapbottle_1" not in poured("Juice", "SoapBottle")
    assert next(iter(poured("Soap", "SoapBottle", "Jug"))) == "soapbottle_1"


@pytest.mark.parametrize("substance", ["Salt", "Pepper"])
def test_a_shaker_for_salt_and_pepper_holds_both(substance):
    assert next(iter(poured(substance, "Jar", "SaltPepperShaker"))) == "saltpeppershaker_1"


def test_what_a_substance_is_in_is_told_even_if_there_is_no_frame_for_it():
    shown = ask(substance="Flour", target="bowl_1")
    assert choice(shown, "source").usual == ("Bag",) and choice(shown, "source").chosen is None


def poured_into(substance: str | None, *vessels: str, candidates=None) -> dict[str, str]:
    """How well each vessel would do to pour a substance into, the best first."""
    things = [Sighting(name=f"{kind.lower()}_1", category=kind) for kind in vessels]
    views = {"counter_1": Look(things=[Sighting(name="milk_carton", category="MilkCarton"), *things])}
    beliefs = Beliefs(context="kitchen", surfaces={"counter_1": "Countertop"}, robot_at="counter_1", views=views)
    said = {"substance": substance} if substance else {}
    return fits(ask(beliefs, source="milk_carton", candidates=candidates, **said), "target")


@pytest.mark.parametrize("substance", ["Milk", None])
def test_what_is_there_to_be_drunk_goes_into_what_one_drinks_from(substance):
    """If nobody says that it is milk, the carton does."""
    assert poured_into(substance, "Vase", "Mug", "SoapBottle", "Pot", "Bowl") == {"mug_1": "usual"}


def test_of_the_vessels_that_were_asked_about_each_says_what_it_is_for():
    names = ("vase_1", "mug_1", "soapbottle_1", "bowl_1")
    found = poured_into("Milk", "Vase", "Mug", "SoapBottle", "Bowl", candidates={"target": names})
    assert found == {"mug_1": "usual", "vase_1": "possible", "bowl_1": "possible", "soapbottle_1": "unlikely"}


def test_two_vessels_for_the_same_purpose_are_left_to_whoever_acts():
    things = [Sighting(name=name, category="Mug") for name in ("mug_1", "mug_2")]
    views = {"counter_1": Look(things=[Sighting(name="milk_carton", category="MilkCarton"), *things])}
    beliefs = Beliefs(context="kitchen", surfaces={"counter_1": "Countertop"}, robot_at="counter_1", views=views)
    target = choice(ask(beliefs, source="milk_carton", substance="Milk"), "target")
    assert target.chosen is None and target.equally_usual == ("mug_1", "mug_2")


def test_without_a_vessel_for_the_purpose_all_stay_possible():
    assert poured_into("Milk", "Vase", "Bowl") == {
        "vase_1": "possible", "bowl_1": "possible", "milk_carton": "unlikely",
    }  # fmt: skip
