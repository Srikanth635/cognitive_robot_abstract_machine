"""
A whole system in one file, to show what a new one has to bring: its objects, its questions with what cannot be right, and its predicates.  It says
how loud things are when they fall.  Run it without a key::

    python a_new_system.py
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.entity_query_language.factories import and_, entity, not_, variable
from krrood.entity_query_language.verbalization.pipeline import verbalize_expression

from kr_systems import (
    NOT_KNOWN,
    NUMBER,
    Contract,
    Evidence,
    InUse,
    IsHypothesis,
    KnowledgeSystem,
    Learned,
    Prepared,
    StandingOf,
    Statement,
    ValueOf,
    YesOrNo,
    one_of,
    record,
)  # fmt: skip


@dataclass(eq=False, kw_only=True)
class Noise(Statement):
    """What it says.  A statement of a system says who it is from."""

    thing: str
    decibels: float
    said_by: str | None = None
    evidence: list[Evidence] = field(default_factory=list)


class NoiseContract(Contract[str, Noise]):
    """What a model is asked, in which form it answers, and what cannot be right."""

    task = "You tell a household robot how loud things are when they fall."
    rules = ("Think of a fall from a table onto a hard floor.",)

    def subject(self, about):
        return f"noise of {about}"

    def background(self, about):
        return {"thing": about}

    def request(self, about):
        return 'Say how loud it is at one metre, in decibels. "found" is "no such thing" for a word that means nothing.'

    def schema(self, about):
        return record(found=one_of(("thing", "no such thing")), decibels=NUMBER)

    def read(self, about, data):
        return Noise(thing=about, decibels=data["decibels"])

    def check(self, about, answer):
        return [] if 0 <= answer.decibels <= 130 else ["The decibels have to be between 0 and 130."]


class Noises(KnowledgeSystem):
    """The system itself."""

    in_use = InUse(lambda: Noises())

    def __init__(self, learned=None):
        self._noises = {"Pan": Noise(thing="Pan", decibels=95)}
        self._learned = Learned(learned, sorts=("noises",), needs=("found",))
        for thing, entry in self._learned["noises"].items():
            self._take_in(thing, entry)

    @property
    def stored(self):
        return [*self._noises.values()]

    def of(self, thing):
        if thing not in self._noises and self._asking is not None:
            data = self._asking.put(NoiseContract(), thing)
            if data is not None:
                self._take_in(thing, self._learned.note("noises", thing, data, self._asking.model.name))
                self._asking.learned.append(thing)
        return self._noises.get(thing, NOT_KNOWN)

    def _take_in(self, thing, entry):
        if entry["answer"]["found"] == "thing":
            self._noises[thing] = NoiseContract().read(thing, entry["answer"])
            self._noises[thing].said_by = entry["model"]


@dataclass(kw_only=True, eq=False)
class LoudnessOf(ValueOf):
    thing: str

    def __call__(self) -> float:
        return Noises.in_use().of(self.thing).decibels


@dataclass(kw_only=True, eq=False)
class IsLoud(YesOrNo):
    thing: str

    @property
    def said(self):
        decibels = Noises.in_use().of(self.thing).decibels
        return decibels if decibels is NOT_KNOWN else decibels > 70


if __name__ == "__main__":
    noises, model = Noises(), Prepared(answers={"noise of Pillow": {"found": "thing", "decibels": 30}})
    thing = variable(str, ["Pan", "Pillow"])
    quiet = entity(thing).where(LoudnessOf(thing=thing) != None, not_(IsLoud(thing=thing)), LoudnessOf(thing=thing) < 50)
    print(verbalize_expression(quiet))
    print("without a model:", quiet.tolist())
    with noises.asking(model) as asked:
        print("with one:", quiet.tolist())
    print(asked)
    noises.of("Pillow").evidence.append(Evidence(agrees=False, what="55 dB", source="a microphone"))
    noise = variable(Noise, noises.stored)
    print(entity(noise).where(and_(IsHypothesis(statement=noise), StandingOf(statement=noise) == "disagreed")).tolist())
