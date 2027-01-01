"""Every property can be asked for in the same form as CRAM's own predicates, side by side with them."""

import importlib
import pkgutil
from pathlib import Path

import pytest
import semantic_digital_twin.reasoning
import semantic_digital_twin.robots
import semantic_digital_twin.semantic_annotations
from krrood.entity_query_language import factories, predicate
from krrood.entity_query_language.factories import and_, entity, not_, or_, set_of, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations import semantic_annotations as twin
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale
from .test_learning import prepared

from kr_systems.knowledge_systems.properties import Cutting, Placing, Pouring, Thing, predicates
from kr_systems.knowledge_systems.properties.asking import _in_use
from kr_systems.knowledge_systems.properties.digital_twin import (
    PREDICATES,
    Affords,
    AffordsGrasping,
    CanHarm,
    HasAHandle,
    HasDisposition,
    IsA,
    IsCuttable,
    IsFragile,
    IsPourable,
    IsRollable,
    IsSharp,
    IsSticky,
    Matches,
    MaterialOf,
    Properties,
    SeenProperties,
    ServesCutting,
    ServesWiping,
    WeightOf,
    WidthOf,
    in_use,
    use,
)


@pytest.fixture(autouse=True)
def nobody_said_what_to_use():
    _in_use.chosen = _in_use.otherwise = None
    yield
    _in_use.chosen = _in_use.otherwise = None


@pytest.fixture
def world():
    world = World.create_with_root_body(root_body_name="root")
    for name, kind, y, z, (length, depth, height) in (
        ("table", twin.Table, 0.0, 0.70, (1.2, 0.8, 0.04)),
        ("apple", twin.Apple, 0.0, 0.755, (0.07, 0.07, 0.07)),
        ("mug", twin.Mug, -0.2, 0.77, (0.09, 0.08, 0.1)),
        ("steel mug", twin.Mug, -0.35, 0.77, (0.09, 0.08, 0.1)),
        ("salt", twin.SaltContainer, 0.2, 0.77, (0.06, 0.06, 0.1)),
        ("mug on the floor", twin.Mug, 3.0, 0.05, (0.09, 0.08, 0.1)),
    ):
        kind.create_with_new_body_in_world(
            name=name,
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=z),
            scale=Scale(x=length, y=depth, z=height),
        )
    root = next(each.root for each in world.semantic_annotations if each.name.name == "steel mug")
    with world.modify_world():
        world.add_semantic_annotation(
            semantic_annotation=SeenProperties(name=PrefixedName(name="seen"), root=root, material="steel")
        )
    return world


@pytest.fixture
def item(world):
    return variable(HasRootBody, [each for each in world.semantic_annotations if not isinstance(each, SeenProperties)])


@pytest.fixture
def table(world):
    return variable(twin.Table, world.semantic_annotations)


def found(variable_, *conditions):
    return {each.name.name for each in entity(variable_).where(*conditions).tolist()}


def test_next_to_a_predicate_of_cram(item, table):
    on_it = SupportedBy(supported=item.root, supporting=table.root)
    assert found(item, on_it, IsFragile(thing=item)) == {"mug"}
    assert found(item, on_it, MaterialOf(thing=item) == "steel") == {"steel mug"}, "the world counts more"
    assert found(item, on_it, IsRollable(thing=item), WeightOf(thing=item) < 0.5) == {"apple"}
    assert found(item, or_(IsRollable(thing=item), and_(not_(on_it), HasAHandle(thing=item)))) == {
        "apple",
        "mug on the floor",
    }


def test_what_is_not_known(item):
    everything = found(item, WidthOf(thing=item) > 0)
    assert len(everything) == 6
    assert found(item, IsFragile(thing=item)) == {"mug", "mug on the floor"}
    assert found(item, IsFragile(thing=item) == None) == {"salt"}
    assert found(item, IsFragile(thing=item) == False) == {"apple", "table", "steel mug"}
    assert found(item, not_(IsFragile(thing=item))) == {"apple", "table", "steel mug", "salt"}, "as not_ is in CRAM"
    assert found(item, IsFragile(thing=item) != None) == everything - {"salt"}
    assert found(item, IsFragile(thing=item) != False) == {"mug", "mug on the floor", "salt"}
    assert found(item, MaterialOf(thing=item) == None) == {"salt"}
    assert found(item, not_(IsSticky(thing=item))) == everything


def test_the_same_as_the_other_form(item):
    properties = Properties()
    for name, each in PREDICATES.items():
        for other_form, this_form in (
            (getattr(properties.of(item), name) == None, each(thing=item) == None),
            (getattr(properties.of(item), name), each(thing=item)),
        ):
            assert found(item, this_form) == found(item, other_form), name


def test_the_relations_take_what_is_in_the_world(item, table):
    assert found(item, Matches(one=item, other=table, action=Placing)) == {
        "apple", "mug", "steel mug", "salt", "mug on the floor",
    }  # fmt: skip
    assert "apple" not in found(item, Affords(thing=item, action=Pouring))
    assert found(item, IsA(thing=item, kind="Mug")) == {"mug", "steel mug", "mug on the floor"}
    assert found(item, HasDisposition(thing=item, disposition="fragile")) == {"mug", "mug on the floor"}
    assert found(item, CanHarm(action=Placing, thing=item, because="fragile")) == {"mug", "mug on the floor"}


def test_values_can_be_part_of_the_answer(item):
    query = set_of(item, weight := WeightOf(thing=item)).where(IsFragile(thing=item))
    assert {(each[item].name.name, each[weight].unit) for each in query.tolist()} == {
        ("mug", "kg"),
        ("mug on the floor", "kg"),
    }


def test_what_to_cut_with_and_what_to_wipe_with(world):
    for number, (name, kind) in enumerate(
        {"knife": twin.CuttingKnife, "tomato": twin.Tomato, "sponge": twin.Sponge, "salt grains": twin.Salt}.items()
    ):
        kind.create_with_new_body_in_world(
            name=name,
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=0.1 * number, z=0.76),
            scale=Scale(x=0.07, y=0.07, z=0.07),
        )
    things = [each for each in world.semantic_annotations if isinstance(each, HasRootBody)]
    item, tool = variable(HasRootBody, things), variable(HasRootBody, things)
    pairs = set_of(item, tool).where(IsCuttable(thing=item), ServesCutting(thing=tool)).tolist()
    found_pairs = {(each[item].name.name, each[tool].name.name) for each in pairs}
    assert found_pairs == {("apple", "knife"), ("tomato", "knife"), ("sponge", "knife")}
    assert found(tool, Affords(thing=tool, action=Cutting, role="tool")) == {"knife"}
    assert found(tool, ServesWiping(thing=tool)) == {"sponge"}
    assert found(item, IsPourable(thing=item)) == {"salt grains"}
    knife = next(each for each in things if each.name.name == "knife")
    with world.modify_world():
        world.add_semantic_annotation(
            semantic_annotation=SeenProperties(name=PrefixedName(name="blunt"), root=knife.root, sharp=False)
        )
    assert not found(tool, ServesCutting(thing=tool)) and not found(tool, IsSharp(thing=tool)), "the world says so"


def test_without_a_query_and_without_a_world():
    assert IsFragile(thing="Mug")() is True and IsFragile(thing="Apple")() is False
    assert MaterialOf(thing="Mug")() == "ceramic"
    thing = variable(Thing, Properties().stored)
    assert entity(thing).where(IsFragile(thing=thing)).tolist() == entity(thing).where(thing.fragile == True).tolist()


def test_a_model_is_only_asked_where_that_is_switched_on(item):
    query = entity(item).where(IsFragile(thing=item) == None)
    assert len(query.tolist()) == 1
    properties, model = Properties(), prepared()
    with properties.asking(model):
        assert in_use() is properties
        assert not query.tolist()
    assert len(model.asked) == 1
    assert in_use() is not properties and len(query.tolist()) == 1
    use(properties)
    assert not query.tolist() and len(model.asked) == 1, "it is known from now on"


@pytest.mark.parametrize(
    ("condition", "words"),
    [
        (lambda mug: IsFragile(thing=mug), "it is fragile"),
        (lambda mug: not_(IsFragile(thing=mug)), "it is not fragile"),
        (lambda mug: HasAHandle(thing=mug), "it has a handle"),
        (lambda mug: not_(AffordsGrasping(thing=mug)), "it does not afford grasping"),
        (lambda mug: WeightOf(thing=mug) < 0.5, "the weight of the Mug is less than 0.5"),
    ],
)
def test_in_english(world, condition, words):
    mug = variable(twin.Mug, world.semantic_annotations)
    text = verbalize_expression(entity(mug).where(condition(mug)))
    assert text == f"Find a Mug such that {words}"


def test_no_name_is_taken_in_cram():
    modules = [factories, predicate]
    for package in (
        semantic_digital_twin.semantic_annotations,
        semantic_digital_twin.reasoning,
        semantic_digital_twin.robots,
    ):
        for each in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
            try:
                modules.append(importlib.import_module(each.name))
            except ImportError:  # it needs something that is not installed here
                continue
    assert len(modules) > 10
    for module in modules:
        assert not set(vars(module)) & set(predicates.__all__), module.__name__


def test_editors_know_the_same_classes():
    written = Path(predicates.__file__).with_suffix(".pyi").read_text()
    assert [each for each in written.splitlines() if each] == [
        each for each in predicates.for_editors().splitlines() if each
    ]
