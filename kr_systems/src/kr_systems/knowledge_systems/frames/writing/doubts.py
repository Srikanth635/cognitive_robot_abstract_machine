"""
The contracts for checking what a language model said before: asking for the same in other words, and asking somebody
else to refute it.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass

from kr_systems.knowledge_systems.frames.frame_classes.slots import Slot, Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.examining import Way
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim
from kr_systems.knowledge_systems.frames.language.contracts import Contract, record
from kr_systems.knowledge_systems.frames.writing.slot_questions import ValueQuestion

KNOWN = "Keep to what holds for the ordinary thing in a household. Answer null if you do not know."


OF_100 = (0, 5, 20, 40, 60, 80, 95)
"""What can be said of how many of 100.  With any number allowed, some answers were shares of 1, and 0.6 was taken for hardly any."""
HOW_MANY = {"type": "number", "enum": list(OF_100)}


@dataclass(frozen=True, kw_only=True)
class AgainQuestion:
    knowledge: KnowledgeBase
    frame: str
    claim: Claim

    @property
    def what(self) -> str:
        return self.claim.slot.replace("_", " ")

    @property
    def in_unit(self) -> str:
        return f", in {self.claim.unit}" if self.claim.unit else ""

    @property
    def word(self) -> dict[str, typing.Any]:
        """The form of a word that it can hold.  If there is a list of them, a whole sentence is no answer."""
        frame = self.knowledge.any_frame(self.frame)
        slot = self.knowledge.slots(frame).get(self.claim.slot) or Slot(name=self.claim.slot, is_text=True)
        options = ValueQuestion(knowledge=self.knowledge, frame=self.frame, slot=slot).options
        if self.claim.value in options:
            return {"type": "string", "enum": sorted(options)}
        return {"type": "string", "description": "One word or two, no sentence."}

    def yardstick(self) -> tuple[str, float] | None:
        """Something related that is known better."""
        knowledge, frame = self.knowledge, self.knowledge.any_frame(self.frame)
        for above in frame.lineage()[1:]:
            for kind in knowledge.kinds:
                if issubclass(kind, above) and not issubclass(kind, frame):
                    known = knowledge.slots(kind).get(self.claim.slot)
                    if (
                        known
                        and isinstance(known.typical, float)
                        and knowledge.claim(kind.__name__, known.name) is None
                    ):
                        return kind.__name__, known.typical
        return None


class AgainContract(Contract[AgainQuestion, Value | None]):
    """One slot of one frame, without a word about what was said before."""

    is_asked_once = True
    task = "Say what is usual for one slot of one kind of thing."
    rules = (KNOWN,)

    def subject(self, question: AgainQuestion) -> str:
        return f"the {question.what} of {question.frame} once more"

    def background(self, question: AgainQuestion) -> dict[str, str]:
        frame = question.knowledge.any_frame(question.frame)
        family = " < ".join(kind.__name__ for kind in frame.lineage())
        return {"frame": f"{family}: {frame.description()}"}

    def schema(self, question: AgainQuestion) -> dict[str, typing.Any]:
        value = question.claim.value
        form = {"type": "boolean" if isinstance(value, bool) else "number"}
        return record(answer={"anyOf": [question.word if isinstance(value, str) else form, {"type": "null"}]})

    def read(self, question: AgainQuestion, data: dict) -> Value | None:
        answer = data["answer"]
        return float(answer) if isinstance(answer, int) and not isinstance(answer, bool) else answer


class OpenContract(AgainContract):
    """The plain question."""

    def request(self, question: AgainQuestion) -> str:
        if isinstance(question.claim.value, bool):
            return f"Does this usually hold for a {question.frame}: {question.what}?"
        return f"What is the usual {question.what} of a {question.frame}{question.in_unit}?"


class RangeContract(AgainContract):
    """What nearly all of them lie between, or how many of a hundred."""

    def request(self, question: AgainQuestion) -> str:
        if isinstance(question.claim.value, bool):
            return f"Of 100 ordinary things called {question.frame}, for how many does this hold: {question.what}?"
        if isinstance(question.claim.value, str):
            return f"Name up to three values for the {question.what} of a {question.frame}, the most common first."
        return (
            f"Between which two values does the {question.what} of nearly every {question.frame} lie{question.in_unit}?"
        )

    def schema(self, question: AgainQuestion) -> dict[str, typing.Any]:
        if isinstance(question.claim.value, bool):
            return record(of_100={"anyOf": [HOW_MANY, {"type": "null"}]})
        if isinstance(question.claim.value, str):
            return record(values={"type": "array", "items": question.word})
        return record(least={"type": "number"}, most={"type": "number"})

    def read(self, question: AgainQuestion, data: dict) -> Value | None:
        if "of_100" in data:
            return None if data["of_100"] in (None, 50) else data["of_100"] > 50
        if "values" in data:
            return next(iter(data["values"]), None)
        least, most = data["least"], data["most"]
        return math.sqrt(least * most) if 0 < least <= most else None


class ComparisonContract(AgainContract):
    """How it is compared to something else, or whether the opposite would be wrong."""

    def request(self, question: AgainQuestion) -> str:
        if isinstance(question.claim.value, float) and (known := question.yardstick()):
            shown = Slot(unit=question.claim.unit).describe(known[1])
            return (
                f"The {question.what} of a {known[0]} is about {shown}. How many times as much is that of a "
                f"{question.frame}? Give a number, such as 0.5 for half as much."
            )
        return f"Somebody says of a {question.frame} that this does not hold: {question.what}. Is that right?"

    def read(self, question: AgainQuestion, data: dict) -> Value | None:
        answer = data["answer"]
        if answer is None:
            return None
        if isinstance(question.claim.value, bool):
            return not answer
        known = question.yardstick()
        return float(answer) * known[1] if known else None


WAYS: dict[Way, AgainContract] = {
    Way.OPENLY: OpenContract(),
    Way.AS_A_RANGE: RangeContract(),
    Way.BY_COMPARISON: ComparisonContract(),
}


def can_be_asked(question: AgainQuestion, way: Way) -> bool:
    """Whether that makes sense for such a value.  Words cannot be compared, nor numbers without a yardstick."""
    if way is not Way.BY_COMPARISON:
        return True
    value = question.claim.value
    return isinstance(value, bool) or isinstance(value, float) and question.yardstick() is not None


@dataclass(frozen=True, kw_only=True)
class RefuteQuestion:
    knowledge: KnowledgeBase
    frame: str
    claims: tuple[Claim, ...]


ENOUGH = {True: 50, False: 20}
"""
Of 100 such things, for how many a statement has to hold to stand, for what is true or false and for everything else.  A colour or a
width can be usual without being that of most.
"""


class RefuteContract(Contract[RefuteQuestion, dict[str, str]]):
    """
    What somebody finds wrong who has to say of every statement how often it holds.  Whoever is only asked what is wrong finds something,
    and takes every exception for an objection.
    """

    is_asked_once = True
    task = (
        "Check what somebody else wrote down. A false statement that you let pass can break something or hurt "
        "somebody, and a true one that you refuse is lost."
    )
    rules = (
        "Take the statements one by one. First say in a few words what is usual for the ordinary thing of that name, and only then how "
        "many of 100 the statement holds for.",
        "Think of 100 ordinary things of that name in ordinary homes, not of rare or broken ones.",
        "A number holds for a thing if that is roughly of the size, so if it has neither half of it nor twice as much. A word holds if "
        "people would say it of the thing, even if they have another word for it as well.",
        "What holds for nearly all gets 95, and what holds for hardly any gets 5. It is a number of things out of 100, and no share of 1.",
    )

    def subject(self, question: RefuteQuestion) -> str:
        return f"what was said of {question.frame}"

    def background(self, question: RefuteQuestion) -> dict[str, str]:
        frame = question.knowledge.any_frame(question.frame)
        family = " < ".join(kind.__name__ for kind in frame.lineage())
        said = [
            f"- {c.slot} = {Slot(unit=c.unit).describe(c.value)}" + (f", because {c.because}" if c.because else "")
            for c in question.claims
        ]
        return {"frame": f"{family}: {frame.description()}", "statements": "\n".join(said)}

    def request(self, question: RefuteQuestion) -> str:
        return f"For how many of 100 ordinary things or cases of {question.frame} does each of these statements hold?"

    def schema(self, question: RefuteQuestion) -> dict[str, typing.Any]:
        said = record(usual={"type": "string", "description": "What is usual, in a few words."}, of_100=HOW_MANY)
        return record(**{claim.slot: said for claim in question.claims})

    def read(self, question: RefuteQuestion, data: dict) -> dict[str, str]:
        found = {}
        for claim in question.claims:
            said = data[claim.slot]
            if said["of_100"] < ENOUGH[isinstance(claim.value, bool)]:
                found[claim.slot] = f"it holds for {said['of_100']:g} of 100. Usual is: {said['usual']}"
        return found


@dataclass(frozen=True, kw_only=True)
class HouseholdQuestion:
    what: str
    said: str
    """What was said against it."""


class HouseholdContract(Contract[HouseholdQuestion, bool]):
    """Whether something is found or done in a home, once somebody said that it is not."""

    task = "Decide whether something has a place in a household."
    rules = (
        "It is enough that ordinary people have it or do it at home now and then, even if others do so for a living.",
        "It has no place there if people would have to go somewhere else for it.",
    )

    def subject(self, question: HouseholdQuestion) -> str:
        return question.what

    def background(self, question: HouseholdQuestion) -> dict[str, str]:
        return {"what_was_said": question.said}

    def request(self, question: HouseholdQuestion) -> str:
        return f"Is {question.what} something that is found or done in a private home?"

    def schema(self, question: HouseholdQuestion) -> dict[str, typing.Any]:
        return record(at_home={"type": "boolean"})

    def read(self, question: HouseholdQuestion, data: dict) -> bool:
        return data["at_home"]
