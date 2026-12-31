"""What rests on the word of a model is a hypothesis, as in every system that builds on the core, and any model of the core can be asked."""

import pytest
from kr_systems import IsHypothesis, NobodyThere, Prepared, SaidBy, StandingOf
from krrood.entity_query_language.factories import and_, entity, not_, variable
from kr_systems.knowledge_systems.frames import Frames, KnowledgeBase, NoSuchName, household
from kr_systems.knowledge_systems.frames.asking.known import KnownSlot
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError, UnreachableError
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.language.models import Claude, steady


@pytest.fixture(scope="module")
def frames():
    return Frames()


def test_what_people_wrote_is_no_hypothesis_and_what_a_model_said_is(frames):
    slot = variable(KnownSlot, frames.statements)
    said = entity(slot).where(IsHypothesis(statement=slot)).tolist()
    assert said == frames.hypotheses and {each.frame.name for each in said} >= {"Avocado"}
    assert not {"Cup", "Mug"} & {each.frame.name for each in said}
    by = said[0].said_by
    assert entity(slot).where(SaidBy(statement=slot) == by).tolist() == [each for each in said if each.said_by == by]
    assert len(entity(slot).where(not_(IsHypothesis(statement=slot))).tolist()) == len(frames.statements) - len(said)


@pytest.mark.parametrize(("seen", "standing"), [([], "open"), ([70.0], "agreed"), ([200.0], "disagreed"), ([70.0, 200.0], "mixed")])
def test_observations_change_the_standing_and_not_that_it_is_a_hypothesis(seen, standing):
    knowledge = Frames().knowledge
    for number, width in enumerate(seen):
        knowledge.record(Evidence(kind="Avocado", slot="width", value=width, individual=f"avocado {number}"))
    slot = variable(KnownSlot, Frames(knowledge).statements)
    asked = and_(slot.name == "width", slot.frame.name == "Avocado", StandingOf(statement=slot) == standing)
    [width] = entity(slot).where(asked).tolist()
    assert width.is_hypothesis and len(width.evidence) == len(seen)


def test_what_a_person_said_takes_its_place():
    knowledge = Frames().knowledge
    knowledge.record(Evidence(kind="Avocado", slot="width", value=75.0, source=Source.PERSON, context=None))
    width = Frames(knowledge).frame("Avocado").usual("width")
    assert width.typical == 75 and not width.is_hypothesis


def test_a_model_of_the_core_can_be_asked():
    frames, model = Frames(KnowledgeBase(describer=household())), Prepared(answers={})
    with frames.asking(model) as asked, pytest.raises(NoSuchName):
        _ = frames.frame("Cup").insulated
    assert model.asked and model.asked[0].subject == "AttributeContract: Cup.insulated" and "No answer was prepared" in str(asked)


def test_errors_of_the_core_become_those_of_the_frames():
    assert issubclass(UnreachableError, NobodyThere) and issubclass(UnreachableError, DescriberError)
    assert steady(Prepared(answers={})).name == "prepared answers"
    assert Claude(client=None).name == "claude-haiku-5-5"
