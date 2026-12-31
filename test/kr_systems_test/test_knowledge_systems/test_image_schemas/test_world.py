"""With a world of the semantic digital twin.  It is skipped where CRAM is not installed."""

import pytest

pytest.importorskip("semantic_digital_twin")

from krrood.entity_query_language.factories import entity, variable  # noqa: E402
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix3Dimensional as Transform  # noqa: E402
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName  # noqa: E402
from semantic_digital_twin.reasoning.predicates import SupportedBy  # noqa: E402
from semantic_digital_twin.world import World  # noqa: E402
from semantic_digital_twin.world_description.connections import Connection6DoF, FixedConnection  # noqa: E402
from semantic_digital_twin.world_description.geometry import Box, Scale  # noqa: E402
from semantic_digital_twin.world_description.shape_collection import ShapeCollection  # noqa: E402
from semantic_digital_twin.world_description.world_entity import Body  # noqa: E402

from kr_systems.knowledge_systems.image_schemas import Containment, ImageSchemas, Standing, Support, compare, scenes_like_now  # noqa: E402
from kr_systems.knowledge_systems.image_schemas.digital_twin import WorldLooks  # noqa: E402

ON_THE_TABLE, ABOVE_IT, IN_THE_ENVELOPE = (0.3, 0, 0.0555), (0.3, 0, 0.5), (-0.3, 0, 0.06)


def box(name, x, y, z):
    return Body(name=PrefixedName(name=name), collision=ShapeCollection(shapes=[Box(scale=Scale(x=x, y=y, z=z))]))


@pytest.fixture
def scene():
    world, root = World(), Body(name=PrefixedName(name="root"))
    table, letter, envelope = box("table", 1, 1, 0.1), box("letter", 0.1, 0.1, 0.01), box("envelope", 0.2, 0.2, 0.02)
    with world.modify_world():
        world.add_connection(connection=FixedConnection(parent=root, child=table))
        for each in (letter, envelope):
            world.add_connection(connection=Connection6DoF.create_with_dofs(world=world, parent=root, child=each))
    put(envelope, (-0.3, 0, 0.0605))
    put(letter, ON_THE_TABLE)
    event = ImageSchemas().imagine("put a letter into an envelope", letter=letter, envelope=envelope, table=table)
    return event, table, letter


def put(body, place):
    x, y, z = place
    body.parent_connection.origin = Transform.from_xyz_rpy(x=x, y=y, z=z, reference_frame=body.parent_connection.parent)


@pytest.mark.parametrize(("place", "numbers"), [(ON_THE_TABLE, [0, 1]), (ABOVE_IT, [2]), (IN_THE_ENVELOPE, [3, 4])])
def test_the_world_tells_which_scene_it_is(scene, place, numbers):
    event, _, letter = scene
    put(letter, place)
    assert [each.number for each in scenes_like_now(event, WorldLooks())] == numbers


def test_what_the_world_says_is_evidence(scene):
    event, _, letter = scene
    put(letter, ABOVE_IT)
    [wrong] = compare(event.scenes[-1], WorldLooks(), source="semantic digital twin")
    assert isinstance(wrong, Containment) and wrong.standing is Standing.DISAGREED


def test_a_predicate_of_cram_in_the_same_query(scene):
    event, table, letter = scene
    support = variable(Support, event.schemas)
    query = entity(support).where(support.supported == letter, support.supporting == table, SupportedBy(supported=support.supported, supporting=table))
    assert [each.supporting for each in query.tolist()] == [table]
    put(letter, ABOVE_IT)
    assert query.tolist() == []
