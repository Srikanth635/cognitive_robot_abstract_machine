"""Statements, and the forms that everything is asked in.  The example of a new system is used as it is."""

import copy
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from krrood.entity_query_language.factories import entity, not_, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems.knowledge_core import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    Evidence,
    IsHypothesis,
    Prepared,
    SaidBy,
    Standing,
    StandingOf,
    Statement,
    ValueOf,
    YesOrNo,
    made,
)  # fmt: skip

sys.path.insert(0, str(Path(__file__).parents[3] / "kr_systems" / "demos" / "knowledge_core"))
from a_new_system import IsLoud, LoudnessOf, Noise, Noises  # noqa: E402

YES, NO = (Evidence(agrees=agrees, what="it was heard", source="a microphone") for agrees in (True, False))


@pytest.mark.parametrize(
    ("evidence", "standing"), [([], "open"), ([YES], "agreed"), ([YES, YES], "agreed"), ([NO], "disagreed"), ([NO, YES], "mixed")]
)
def test_a_hypothesis_stays_one_whatever_is_observed(evidence, standing):
    said = Noise(thing="Cup", decibels=60, said_by="a model", evidence=evidence)
    assert said.standing is Standing(standing) and said.is_hypothesis
    assert not Noise(thing="Cup", decibels=60, evidence=evidence).is_hypothesis
    with pytest.raises(AttributeError):
        said.standing = Standing.AGREED


def test_a_frozen_dataclass_can_be_a_statement():
    @dataclass(frozen=True)
    class Fact(Statement):
        text: str
        said_by: str | None = None

    assert Fact("x", "a model").is_hypothesis and not Fact("x").is_hypothesis and Fact("x").standing == "open"


def test_statements_can_be_queried():
    noises = [Noise(thing="Cup", decibels=60, said_by="a model", evidence=[NO]), Noise(thing="Pan", decibels=95)]
    noise = variable(Noise, noises)
    assert entity(noise).where(IsHypothesis(statement=noise)).tolist() == noises[:1]
    assert entity(noise).where(not_(IsHypothesis(statement=noise))).tolist() == noises[1:]
    assert entity(noise).where(SaidBy(statement=noise) == "a model", StandingOf(statement=noise) == "disagreed").tolist() == noises[:1]
    assert verbalize_expression(entity(noise).where(StandingOf(statement=noise) == "open")).startswith("Find a Noise such that")


def test_a_model_is_only_asked_when_told_to(tmp_path):
    noises = Noises(learned=tmp_path / "file")
    model = Prepared(answers={"noise of Pillow": {"found": "thing", "decibels": 30}, "noise of Xyz": {"found": "no such thing", "decibels": 0}})
    thing = variable(str, ["Pan", "Pillow", "Xyz"])
    quiet = entity(thing).where(LoudnessOf(thing=thing) < 50)
    assert quiet.tolist() == [] and not model.asked and Noises.in_use() is not noises
    with noises.asking(model) as asked:
        assert Noises.in_use() is noises and quiet.tolist() == ["Pillow"]
    assert asked.learned == ["Pillow", "Xyz"] and noises._asking is None and Noises.in_use() is not noises
    [said] = noises.hypotheses
    assert said.said_by == "prepared answers" and [each.thing for each in noises.stored] == ["Pan", "Pillow"]
    assert Noises(learned=tmp_path / "file").of("Pillow").decibels == 30


def test_yes_or_no_can_be_compared_with_what_is_not_known():
    thing = variable(str, ["Pan", "Xyz"])
    assert entity(thing).where(IsLoud(thing=thing)).tolist() == ["Pan"]
    assert entity(thing).where(not_(IsLoud(thing=thing))).tolist() == ["Xyz"]
    assert entity(thing).where(IsLoud(thing=thing) == False).tolist() == []
    assert entity(thing).where(IsLoud(thing=thing) == None).tolist() == ["Xyz"]


def test_predicates_can_be_made_from_names():
    class Has(YesOrNo):
        letter = ""

        @property
        def said(self):
            return self.letter in self.word

    class Count(ValueOf):
        letter = ""

        def __call__(self):
            return self.word.count(self.letter)

    has = made(Has, "HasAnA", "Whether it has an a.", module=__name__, about="word", letter="a")
    count = made(Count, "NumberOfAsOf", "How many.", module=__name__, about="word", holds=int, letter="a")
    word = variable(str, ["banana", "plum", "pear"])
    assert entity(word).where(has(word=word), count(word=word) > 1).tolist() == ["banana"]
    assert count(word="banana")() == 3 and count.__call__.__annotations__["return"] is int


def test_what_is_not_known_is_one_object():
    assert pickle.loads(pickle.dumps(NOT_KNOWN)) is copy.deepcopy(NOT_KNOWN) is NOT_KNOWN
    assert pickle.loads(pickle.dumps(DOES_NOT_APPLY)) is DOES_NOT_APPLY
    assert NOT_KNOWN == None and not NOT_KNOWN and not NOT_KNOWN < 1 and not NOT_KNOWN != 1 and NOT_KNOWN.anything is NOT_KNOWN
