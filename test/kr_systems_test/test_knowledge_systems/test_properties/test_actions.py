"""The actions, what they need and bring out, and the advice for them."""

import pytest

from kr_systems import Happening
from kr_systems.knowledge_systems.properties import (
    About,
    Affords,
    CanHarm,
    Cutting,
    Matches,
    MovingAndPickingUp,
    MovingAndPlacing,
    MovingAround,
    Mug,
    Navigating,
    NoSuchName,
    PickingUp,
    Placing,
    Pouring,
    Properties,
    PropertyError,
    Wiping,
    action_with,
)
from kr_systems.knowledge_systems.properties.actions import action_called
from kr_systems.knowledge_systems.properties.advice import advise


@pytest.fixture(scope="module")
def properties():
    return Properties()


def traits(needs):
    return {(each.role, each.trait) for each in needs}


def cares(advice):
    return {each.trait: each for each in advice if each.about is About.CARE}


def test_what_the_actions_need(properties):
    needs = {kind: traits(properties.action(kind).needs) for kind in (PickingUp, Placing, Pouring, Navigating)}
    assert needs[PickingUp] == {("target", "graspable")}
    assert needs[Placing] == {("target", "placeable"), ("destination", "supporting")}
    assert needs[Pouring] == {("substance", "pourable"), ("source", "emptiable"), ("target", "fillable")}
    assert needs[Navigating] == {("ground", "drivable")}
    assert traits(properties.action(MovingAndPickingUp).needs) == needs[Navigating] | needs[PickingUp]
    assert traits(properties.action(MovingAndPlacing).needs) == needs[Navigating] | needs[Placing]


def test_only_what_is_carried_can_come_to_harm_while_moving(properties):
    fetching, bringing = properties.action(MovingAndPickingUp), properties.action(MovingAndPlacing)
    assert {each.during for each in fetching.dangers} == {"PickingUp"}
    assert {each.during for each in bringing.dangers} == {"Navigating", "Placing"}


@pytest.mark.parametrize(
    ("name", "kind"),
    [("PickUpAction", PickingUp), ("PlaceAction", Placing), ("PouringAction", Pouring), ("NavigateAction", Navigating),
     ("MoveAndPickUpAction", MovingAndPickingUp), ("MoveAndPlaceAction", MovingAndPlacing), ("picking up", PickingUp)],
)  # fmt: skip
def test_the_actions_of_cram_are_known_by_their_names(properties, name, kind):
    assert isinstance(properties.action(name), kind)


def test_cutting(properties):
    cutting = properties.action("CuttingAction")
    assert traits(cutting.needs) == {("target", "cuttable"), ("tool", "cutting"), ("base", "backing")}
    good = properties.advice(Cutting, target="Tomato", tool="CuttingKnife", base="CuttingBoard")
    assert {each.about for each in good} == {About.CARE}
    assert "by the handle" in cares(good)["wounding"].care and "where it cannot roll" in cares(good)["rollable"].care
    bad = properties.advice(Cutting, target="Mug", tool="Spoon", base="Pillow")
    assert {each.role for each in bad if each.about is About.DOES_NOT_SUIT} == {"target", "tool", "base"}


def test_not_everything_sharp_is_there_to_cut_with(properties):
    """The frame generator said of these seven that they are sharp, and leaves that to this system now."""
    for name in ("CuttingKnife", "Scissors", "Fork", "Peeler", "Grater", "Corkscrew", "Blender"):
        thing = properties.of(name)
        assert thing.sharp is True and thing.wounding is True, name
        assert thing.cutting is (name in ("CuttingKnife", "Scissors")), name
    fork = properties.kind("Fork")(name="fork_1", material="plastic")
    assert fork.cutting is False


def test_wiping(properties):
    assert traits(properties.action("WipingAction").needs) == {("target", "wipeable"), ("tool", "wiping")}
    advice = properties.advice(Wiping, target="Table", tool="Sponge")
    assert [(each.role, each.care) for each in advice] == [("target", ("with little water",))], "since it is wooden"
    assert not properties.advice(Wiping, target="Window", tool="PaperTowel")
    assert properties.advice(Wiping, target="Pillow", tool="Spoon")[0].about is About.DOES_NOT_SUIT


@pytest.mark.parametrize(
    ("one", "other", "action", "holds"),
    [("Tomato", "Scissors", Cutting, True), ("CuttingBoard", "Tomato", Cutting, True), ("Knife", "CuttingBoard", Cutting, False),
     ("Mug", "Knife", Cutting, False), ("Cloth", "Countertop", Wiping, True), ("Cloth", "Tomato", Wiping, False),
     ("Salt", "Pot", Pouring, True), ("Butter", "Pot", Pouring, False)],
)  # fmt: skip
def test_what_goes_together(properties, one, other, action, holds):
    with_that = properties.of(one), properties.of(other)
    assert Matches(one=with_that[0], other=with_that[1], action=action)() is holds
    assert Matches(one=with_that[1], other=with_that[0], action=action)() is holds


def test_the_actions_and_roles_are_those_of_the_frame_generator(properties):
    """As they were there on 26 December 2026.  Those with ``hand``, ``agent`` and what one passes on the way are only here."""
    there = {
        PickingUp: {"target"}, Placing: {"target", "destination"}, Pouring: {"substance", "source", "target"},
        Cutting: {"target", "tool", "base"}, Wiping: {"target", "tool"}, Navigating: {"target"},
    }  # fmt: skip
    for kind, roles in there.items():
        ours = {role.name for role in kind.roles if not role.is_agent}
        assert ours - {"ground", "obstacle", "item"} == roles, kind.__name__


def test_the_names_from_before_still_work(properties):
    assert MovingAround is Navigating and properties.action("MovingAround") is properties.action("Navigating")
    for action in (PickingUp, MovingAndPlacing):
        before, now = (properties.advice(action, **{role: "Mug"}) for role in ("item", "target"))
        assert [str(each) for each in before] == [str(each) for each in now] and before
        assert Affords(thing="Mug", action=action, role="item")()
        assert CanHarm(action=action, thing="Mug", role="item")()
    assert Matches(one="Mug", other="Table", action=Placing, role="item")()
    assert Matches(one="Mug", other="Table", role="item")()
    assert not Matches(one="Table", other="Mug", role="item")()
    with pytest.raises(PropertyError, match="twice"):
        properties.advice(PickingUp, item="Mug", target="Mug")


def test_what_is_carried_has_its_own_role_only_while_navigating(properties):
    assert CanHarm(action=Navigating, thing="Mug", role="item")()
    assert not CanHarm(action=Navigating, thing="Mug", role="target")(), "one only goes there"
    assert {each.role for each in properties.action(MovingAndPlacing).dangers} == {"target"}


def test_advice_follows_from_the_dispositions(properties):
    usual = cares(properties.advice(PickingUp, target="Mug"))
    steel = cares(properties.advice(PickingUp, target=Mug(name="mug_3", material="steel")))
    assert "gently" in usual["fragile"].care and "ceramic" in usual["fragile"].because
    assert "fragile" not in steel and "by the handle" in steel["heatable"].care


def test_what_cannot_happen_now_is_not_warned_of(properties):
    empty, full = (Mug(name="m", fill_level=level) for level in (0, 0.8))
    assert empty.spillable is True, "it is still disposed to it"
    assert "spillable" not in cares(properties.advice(PickingUp, target=empty))
    assert "as long as" not in cares(properties.advice(PickingUp, target=full))["spillable"].words
    assert "as long as" in cares(properties.advice(PickingUp, target="Mug"))["spillable"].words


def test_what_is_tilted_on_purpose_is_not_to_be_kept_upright(properties):
    assert cares(properties.advice(Pouring, source="Mug"))["spillable"].care == ("slowly",)


def test_an_apple_rolls_off_a_table_and_not_out_of_a_bowl(properties):
    assert "rollable" in cares(properties.advice(Placing, target="Apple", destination="Table"))
    advice = properties.advice(Placing, target="Apple", destination="Bowl")  # a bowl has no even area, and that is told
    assert "rollable" not in cares(advice)


def test_what_does_not_suit_is_told_and_not_refused(properties):
    first = properties.advice(Pouring, substance="Milk", target="Plate")[0]
    assert first.about is About.DOES_NOT_SUIT and first.role == "target" and "hollow" in first.because


def test_measures(properties):
    words = [each.words for each in properties.advice(PickingUp, target="Mug") if each.about is About.MEASURE]
    assert any("12 mm" in each for each in words) and any("0.35 kg" in each for each in words)


def test_wrong_roles_and_names_are_told(properties):
    with pytest.raises(NoSuchName, match="target"):
        properties.advice(PickingUp, thing="Mug")
    with pytest.raises(NoSuchName, match="Mug"):
        properties.advice(PickingUp, item="Mugg")


def test_nothing_is_poured_into_what_is_full_or_out_of_what_is_empty():
    def unsuited(**things):
        return {(each.role, each.words) for each in advise("Pouring", things) if each.about == About.DOES_NOT_SUIT}

    full, empty, unseen = Mug(name="full", fill_level=0.95), Mug(name="empty", fill_level=0), Mug(name="unseen")
    assert unsuited(target=full) == {("target", "it is full already")}
    assert unsuited(source=empty) == {("source", "there is nothing in it")}
    assert not unsuited(target=empty) and not unsuited(source=full) and not unsuited(target=unseen, source=unseen)


def test_of_a_vessel_that_nobody_looked_into_both_weights_are_told():
    def weight(mug):
        return next(each.words for each in advise("PickingUp", {"target": mug}) if "weighs" in each.words)

    assert "empty, and up to 0.85 kg" in weight(Mug(name="Mug"))
    assert weight(Mug(name="full", fill_level=1)) == "it weighs about 0.65 kg"


# Whatever the action is ----------------------------------------------------------------------------


def test_what_can_go_wrong_follows_from_what_happens():
    """Two actions that nobody has laid down, and that never occur in the code, get the same care as those that are laid down."""
    properties = Properties()
    held = action_with("Stirring", {"tool": frozenset({Happening.HELD}), "vessel": frozenset()})
    assert {each.trait for each in properties.advice(held, tool="Glass")} >= {"fragile", "spillable"}
    assert not properties.advice(held, vessel="Glass"), "nothing happens to it"

    moved = action_with("ShelvingAway", {"item": frozenset({Happening.HELD, Happening.SET_DOWN, Happening.LET_GO})})
    placed = {(each.trait, each.care) for each in properties.advice("Placing", target="Glass")}
    assert {(each.trait, each.care) for each in properties.advice(moved, item="Glass")} == placed


def test_what_is_needed_follows_from_what_happens():
    properties = Properties()
    pumping = action_with("Pumping", {"source": frozenset({Happening.EMPTIED}), "drain": frozenset({Happening.FILLED})})
    assert {(each.role, each.trait) for each in pumping.needs} == {("source", "emptiable"), ("drain", "fillable")}
    unsuitable = [each.role for each in properties.advice(pumping, source="Glass", drain="Plate") if each.about is About.DOES_NOT_SUIT]
    assert unsuitable == ["drain"]


def test_an_action_that_is_laid_down_stays_what_it_is():
    assert action_with("PickUpAction", {"thing": frozenset({Happening.PRESSED})}) is Properties().action("PickingUp")


def test_a_hollow_thing_will_do_where_things_are_put_down_and_a_solid_one_does_not(properties):
    """Once a drawer did not suit as a place for a knife, since it has no flat top."""
    (need,) = (each for each in properties.action(Placing).needs if each.role == "destination")
    suits = {name: need.is_met_by(properties.of(name)) for name in ("Table", "Bowl", "Apple")}
    assert suits == {"Table": True, "Bowl": True, "Apple": False}
    assert need.is_ruled_out_by(properties.of("Apple")) and not need.is_ruled_out_by(properties.of("Bowl"))


def test_a_danger_that_takes_a_state_is_unseen_until_the_world_tells():
    from kr_systems.knowledge_systems.properties.dispositions import Breaking, GettingHot, Spilling

    assert GettingHot.needs_a_state and Spilling.needs_a_state and not Breaking.needs_a_state


def test_advice_says_when_nobody_knows_whether_something_breaks():
    properties, bamboo = Properties(), Mug(name="bamboo mug", material="bamboo")
    [said] = [each for each in properties.advice(PickingUp, target=bamboo) if each.about is About.NOT_KNOWN]
    assert "fragile" in said.words and "bamboo" in said.because and not said.care
    assert About.NOT_KNOWN not in {each.about for each in properties.advice(PickingUp, target="Mug")}


def test_a_material_is_the_same_with_a_space_or_a_capital():
    assert Mug(name="it", material=" Stainless  Steel ").material == "steel"


def test_what_is_carried_comes_to_the_same_harm_as_on_the_way_to_where_it_is_placed(properties):
    carrying, placing = action_called("CarryAction"), action_called("MoveAndPlaceAction")
    on_the_way = [(each.role, each.hazard) for each in placing.dangers if each.during == Navigating.__name__]
    assert [(each.role, each.hazard) for each in carrying.dangers] == on_the_way
    assert [each.hazard for each in carrying.dangers if each.role == "target"]
