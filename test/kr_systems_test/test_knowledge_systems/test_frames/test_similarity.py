"""The similarity network: which frame to try next, and what would speak for it."""

from .test_network import network, of

from kr_systems.knowledge_systems.frames import ExampleDescriber, KnowledgeBase, Lookalike
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.knowledge.matching import Difference, Link
from kr_systems.knowledge_systems.frames.knowledge.similarity import Similarities


def test_two_frames_that_differ_in_one_thing_are_near():
    near = Similarities(knowledge=KnowledgeBase(describer=Lookalike())).of("Glass")
    assert near and all(neighbour.basis in ("advice", "comparison") for neighbour in near)
    assert "Cup" in [neighbour.kind for neighbour in near]


def test_nothing_is_near_to_itself_or_to_what_it_is_a_kind_of():
    knowledge = KnowledgeBase(describer=ExampleDescriber())
    knowledge.kind_or_new("MilkCarton", Item)
    similarities = Similarities(knowledge=knowledge)
    for kind in knowledge.kinds:
        names = [neighbour.kind for neighbour in similarities.of(kind.__name__)]
        assert len(names) == len(set(names)) <= knowledge.settings.recognising.neighbours
        assert not {base.__name__ for base in kind.__mro__} & set(names)


def test_what_was_found_out_goes_first():
    knowledge = KnowledgeBase(describer=Lookalike())
    unusual = Difference(slot="height", direction="less")
    knowledge.similarities.append(Link(kind="Cup", differences=(unusual,), instead="Apple"))
    first, *_ = Similarities(knowledge=knowledge).of("Cup")
    assert (first.kind, first.basis, first.differences) == ("Apple", "experience", (unusual,))


def test_the_links_lead_to_frames_in_the_network():
    picture = network()
    nodes = {node.id: node for node in picture.frames}
    linked = [(node, similar) for node in picture.frames for similar in node.similar]
    assert linked
    for node, similar in linked:
        other = nodes[similar.frame]
        assert other.role == "similar kind" or other.grounding
        assert other.kind != node.kind
    cup = of(picture, "cup_1")
    assert any("without a handle" in similar.condition for similar in cup.similar)


def test_a_similar_frame_shows_what_is_usual_for_it():
    kinds = [node for node in network().frames if node.role == "similar kind"]
    assert kinds
    for node in kinds:
        assert node.slots and all(slot.status == "default" for slot in node.slots)
        assert not node.grounding  # nobody claims that there is one
