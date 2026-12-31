"""How the knowledge base is put together, and what belongs to one robot or one topic only."""

import pytest

from kr_systems.knowledge_systems.frames import ExampleDescriber, FrameGenerator, KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase as Facade


def test_every_part_can_be_used_without_the_whole():
    """The classes and the defaults need nothing but what was learned."""
    from kr_systems.knowledge_systems.frames.knowledge.classes import Classes
    from kr_systems.knowledge_systems.frames.knowledge.defaults import Defaults
    from kr_systems.knowledge_systems.frames.knowledge.settings import Settings
    from kr_systems.knowledge_systems.frames.knowledge.store import Store

    store = Store()
    classes = Classes(store)
    slots = Defaults(store, classes, Settings()).slots(classes.kind("Cup"))
    assert slots["width"].typical == 80


def test_the_knowledge_base_only_passes_things_on():
    """Whoever adds logic to it should have added it to one of its parts."""
    import inspect

    own = [f for n, f in vars(Facade).items() if inspect.isfunction(f) and not n.startswith("__")]
    assert own and all(len(inspect.getsource(f).splitlines()) <= 8 for f in own)


def test_there_is_one_procedure_for_finding_a_frame():
    """Things, rooms, situations and stories say how one frame is held against what is seen, and share the search."""
    from kr_systems.knowledge_systems.frames.knowledge.matching import Matcher
    from kr_systems.knowledge_systems.frames.knowledge.recognition import FrameMatcher
    from kr_systems.knowledge_systems.frames.knowledge.rooming import RoomMatcher
    from kr_systems.knowledge_systems.frames.knowledge.situating import SituationMatcher
    from kr_systems.knowledge_systems.frames.knowledge.storytelling import StoryMatcher

    matchers = {FrameMatcher, RoomMatcher, SituationMatcher, StoryMatcher}
    assert set(Matcher.__subclasses__()) == matchers
    assert not any({"search", "_try", "_instead", "_rank"} & set(vars(matcher)) for matcher in matchers)


@pytest.mark.parametrize(
    "text", ["pour the milk into the bowl", "the cup fell off the table", "two people want breakfast", "tidy up"]
)
def test_nothing_unseen_is_shown_as_observed(text):
    """Without a believed world, everything in the room is only assumed."""
    generator = FrameGenerator(knowledge=KnowledgeBase(describer=ExampleDescriber()))
    picture = generator.understand(text).representation()
    assert picture.of_role("scene")[0].slots
    seen = [f"{n.id}.{s.name}" for n in picture.frames for s in n.slots if s.status == "observed"]
    assert not seen


def test_the_mind_only_holds_things_together():
    """Believing, choosing and doing each have a class of their own."""
    import inspect

    from kr_systems.knowledge_systems.frames.mind import mind

    assert len(inspect.getsource(mind).splitlines()) <= 250


def test_what_needs_no_mind_does_not_ask_for_one():
    import dataclasses

    from kr_systems.knowledge_systems.frames.mind.believer import Believer
    from kr_systems.knowledge_systems.frames.mind.novelties import Novelties
    from kr_systems.knowledge_systems.frames.mind.places import Places

    for part in (Believer, Places, Novelties):
        assert "mind" not in {f.name for f in dataclasses.fields(part)}
