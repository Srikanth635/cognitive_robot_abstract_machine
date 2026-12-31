"""
Several answers to the same question, made into one.  A language model does not say the same twice.  But what matters
for whatever uses a frame, such as its parent or what an action expects, is said in the same way most of the time.  So
the question is put until most answers have that in common, and what is left to chance, such as numbers and what is
mentioned besides, is what most of these say or what lies in the middle.
"""

from __future__ import annotations

import collections
import json
import statistics
import typing
from dataclasses import dataclass

Data = typing.Any
"""What JSON can hold."""

KEYS = ("name", "slot", "property", "role", "condition", "where", "sign", "do", "kind", "value", "action")
"""What tells one record in a list from the others, the first of these that it has."""
WORDING = ("summary", "sentence", "because", "description", "difference", "like", "words")
"""What may be said in any words, or only explains the rest."""

MAIN = "action"
"""What everything else in a record depends on: who takes part in one action says nothing of another."""
ENDS = ("least", "most")
"""How far a number goes, which is as much left to chance as the number.  Some answers may leave it out."""


@dataclass(frozen=True, kw_only=True)
class Vote:
    """Answers that keep the contract, held against each other."""

    answers: tuple[Data, ...]
    beside: tuple[str, ...] = ()
    """Names of further fields that two answers may differ in and still come to the same."""
    is_separable: bool = False
    """Whether an answer is a mere list, of which each item is right or wrong by itself."""

    @property
    def groups(self) -> list[list[Data]]:
        """The answers by what matters in them, the largest group first.  The order they came in makes no difference."""
        found = collections.defaultdict(list)
        for answer in sorted(self.answers, key=_written):
            found[_written(self._outline(answer))].append(answer)
        return [found[outline] for outline in sorted(found, key=lambda outline: (-len(found[outline]), outline))]

    def is_settled(self, voices: int) -> bool:
        """Whether more than half of all voices agree already, so that nobody else has to be asked."""
        return bool(self.answers) and len(self.groups[0]) * 2 > voices

    def merged(self) -> Data:
        """
        What the largest group says, with what is beside the point settled one by one.  If the items of an answer do
        not depend on each other and no group has most of the answers, that is what most answers say of each item.
        """
        largest = self.groups[0]
        is_split = self.is_separable and len(largest) * 2 <= len(self.answers)
        return _merge(sorted(self.answers, key=_written) if is_split else largest)

    def typical(self) -> Data:
        """The answer of the largest group that the others are closest to, as it was given."""
        return _closest(self.groups[0])

    def _outline(self, data: Data) -> Data:
        """What is left without wording, numbers and what is beside the point."""
        if isinstance(data, dict):
            return {
                name: self._outline(value)
                for name, value in data.items()
                if name not in (*WORDING, *ENDS, *self.beside)
            }
        if isinstance(data, list):
            return sorted((self._outline(item) for item in data), key=_written)
        return "a number" if _is_number(data) else data


def _closest(answers: list[Data]) -> Data:
    return min(answers, key=lambda one: (round(sum(_distance(one, other) for other in answers), 9), _written(one)))


def _distance(one: Data, other: Data) -> float:
    """How much two answers differ, from 0 to 1."""
    if _is_number(one) and _is_number(other):
        largest = max(abs(one), abs(other))
        return min(1.0, abs(one - other) / largest) if largest else 0.0
    if isinstance(one, list) and isinstance(other, list):
        one, other = _by_key(one), _by_key(other)
    if isinstance(one, dict) and isinstance(other, dict):
        names = sorted({*one, *other})
        return statistics.fmean(_distance(one.get(n), other.get(n)) for n in names) if names else 0.0
    return float(type(one) is not type(other) or one != other)


def _merge(answers: list[Data]) -> Data:
    """What lies in the middle of numbers, and what most say of everything else."""
    said = [answer for answer in answers if answer is not None]
    if len(said) * 2 > len(answers):  # what it is matters only to those who say that there is something
        answers = said
    elif len(said) * 2 < len(answers):
        return None
    if all(isinstance(answer, dict) and MAIN in answer for answer in answers):  # the rest only makes sense together with that
        counts = collections.Counter(answer[MAIN] for answer in answers)
        most = min(counts, key=lambda each: (-counts[each], each or ""))
        answers = [answer for answer in answers if answer[MAIN] == most]
    chosen = _closest(answers)
    if _is_number(chosen):
        return statistics.median_low([answer for answer in answers if _is_number(answer)])
    if isinstance(chosen, dict):
        comparable = [a for a in answers if isinstance(a, dict) and a.get("unit") == chosen.get("unit")]
        return {name: _merge([answer[name] for answer in comparable if name in answer]) for name in chosen}
    if isinstance(chosen, list):
        lists = [_by_key(answer) for answer in answers if isinstance(answer, list)]
        shared = [key for key in _by_key(chosen) if sum(key in other for other in lists) * 2 > len(lists)]
        others = sorted({key for other in lists for key in other} - set(shared))
        shared += [key for key in others if sum(key in other for other in lists) * 2 > len(lists)]
        return [_merge([other[key] for other in lists if key in other]) for key in shared]
    counts = collections.Counter(_written(answer) for answer in answers)
    return json.loads(min(counts, key=lambda written: (-counts[written], written)))


def _by_key(items: list[Data]) -> dict[str, Data]:
    """The items by what they are about.  If two are about the same, the second one counts as another."""
    found: dict[str, Data] = {}
    for item in items:
        about = next((item[key] for key in KEYS if key in item), item) if isinstance(item, dict) else item
        key, number = _written(about), 1
        while key in found:
            number += 1
            key = f"{_written(about)} #{number}"
        found[key] = item
    return found


def _is_number(value: Data) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _written(answer: Data) -> str:
    return json.dumps(answer, sort_keys=True)
