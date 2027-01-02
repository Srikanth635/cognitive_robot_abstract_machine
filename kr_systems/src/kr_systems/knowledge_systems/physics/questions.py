"""
What a language model is asked: the traits of a sort of thing that nobody has measured.

It is never asked what will happen. That is worked out from its answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from kr_systems import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    NUMBER,
    Contract,
    NotKnown,
    one_of,
    record,
    violations,
)
from kr_systems.forms import Schema
from krrood.patterns.called_positionally import called_positionally
from typing_extensions import Any, Mapping, Sequence

from kr_systems.knowledge_systems.physics.things import (
    Origin,
    PhysicalThing,
    Trait,
    TraitName,
)

# %% the form of the answer


class AnswerField(StrEnum):
    """
    The fields of an answer that are no traits.
    """

    FOUND = "found"
    LOW = "low"
    HIGH = "high"


class Found(StrEnum):
    """
    Whether the words mean anything.
    """

    THING = "thing"
    NO_SUCH_THING = "no such thing"


@dataclass(frozen=True, kw_only=True)
class EstimatedTrait:
    """
    One trait that a model is asked for.
    """

    trait_name: TraitName
    """
    Which one.
    """

    words: str
    """
    What the model is told of it, with its unit.
    """

    without_range: float | NotKnown | None = None
    """
    What it means if the model gives no range, or None if it has to give one.
    """

    @property
    def schema(self) -> Schema:
        """
        The form of the answer for this trait.
        """
        span = record(low=NUMBER, high=NUMBER)
        if self.without_range is None:
            return span
        return {"anyOf": [span, {"type": "null"}]}


# %% the question


@dataclass(kw_only=True)
class EstimateTraits(Contract[str, PhysicalThing]):
    """
    Asks for the mechanical traits of a sort of thing, each as a range.
    """

    known: Mapping[TraitName, Trait] = field(default_factory=dict)
    """
    What others know of the thing already, so that nobody is asked for it.
    """

    densest_contents: float = 2000.0
    """
    Nothing that is kept in an open vessel is denser, in kilograms per cubic metre.
    """

    task = (
        "You estimate mechanical properties of household things for a robot with two "
        "fingers that have rubber tips."
    )
    rules = (
        "Give each as a range that nine of ten such things in households lie in, and "
        "no wider.",
        "Think of the thing as it is usually used: clean and dry.",
        "Use the units that are named, and no others.",
        "If a material or another detail is named with the thing, go by that.",
    )

    @property
    def estimated_traits(self) -> Sequence[EstimatedTrait]:
        """
        What is asked for.
        """
        return (
            EstimatedTrait(
                trait_name=TraitName.FRICTION_IN_HAND,
                words="static friction coefficient between it and a rubber fingertip",
            ),
            EstimatedTrait(
                trait_name=TraitName.FRICTION_ON_SURFACE,
                words="static friction coefficient between it and a wooden or laminated "
                "table",
            ),
            EstimatedTrait(
                trait_name=TraitName.EMPTY_MASS,
                words="mass in kilograms with nothing in it, or the same as full_mass if "
                "it is never emptied while it is handled, such as an egg or a book",
            ),
            EstimatedTrait(
                trait_name=TraitName.FULL_MASS,
                words="mass in kilograms when it is full of what usually goes into it, "
                "or simply its mass if nothing goes into it",
            ),
            EstimatedTrait(
                trait_name=TraitName.BASE_RADIUS,
                words="half of the shortest distance across what it stands or lies on, "
                "in metres",
            ),
            EstimatedTrait(
                trait_name=TraitName.INNER_RADIUS,
                words="half the inner width, in metres, or null if it is no vessel with "
                "an open top out of which liquid could slosh",
                without_range=DOES_NOT_APPLY,
            ),
            EstimatedTrait(
                trait_name=TraitName.INNER_HEIGHT,
                words="inner height in metres, or null in the same case",
                without_range=DOES_NOT_APPLY,
            ),
            EstimatedTrait(
                trait_name=TraitName.BEARABLE_PRESS,
                words="force in newtons with which each of two opposite fingertips can "
                "press on its sides before it is dented, crushed or broken, or null if "
                "300 newtons do it no harm",
                without_range=math.inf,
            ),
            EstimatedTrait(
                trait_name=TraitName.BEARABLE_LANDING_SPEED,
                words="speed in metres per second with which it can land on a hard "
                "table on its base before it breaks, cracks or is damaged, or null if "
                "a fall from 1 metre does it no harm",
                without_range=math.inf,
            ),
        )

    @property
    def asked_traits(self) -> Sequence[EstimatedTrait]:
        """
        Those that nobody knows yet.
        """
        return [x for x in self.estimated_traits if x.trait_name not in self.known]

    @called_positionally
    def subject(self, about: str) -> str:
        return f"traits of {about}"

    @called_positionally
    def background(self, about: str) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        lines = [f"{each.trait_name}: {each.words}" for each in self.asked_traits]
        known = [
            f"{each.trait_name}: {each.value.lower:.3g} to {each.value.upper:.3g}"
            for each in self.known.values()
        ]
        told = {"known_already": "\n".join(known)} if known else {}
        return {"thing": about, "properties": "\n".join(lines), **told}

    @called_positionally
    def request(self, about: str) -> str:
        return (
            f'Estimate these properties. "{AnswerField.FOUND}" is '
            f'"{Found.NO_SUCH_THING}" only if the word means no thing at all.'
        )

    @called_positionally
    def schema(self, about: str) -> Schema:
        traits = {str(each.trait_name): each.schema for each in self.asked_traits}
        return record(**{AnswerField.FOUND: one_of(Found)}, **traits)

    @called_positionally
    def read(self, about: str, data: dict[str, Any]) -> PhysicalThing:
        return PhysicalThing(
            thing_name=about,
            sort=about,
            **{
                str(each.trait_name): self._read_trait(
                    estimated=each, span=data[each.trait_name]
                )
                for each in self.estimated_traits
                if each.trait_name in data
            },
            **{name: known for name, known in self.known.items() if name not in data},
        )

    @staticmethod
    def _read_trait(
        *, estimated: EstimatedTrait, span: dict[str, float] | None
    ) -> Trait | NotKnown:
        """
        :return: One trait of the answer.
        """
        if span is None and isinstance(estimated.without_range, NotKnown):
            return estimated.without_range
        lower = upper = estimated.without_range
        if span is not None:
            # An answer with its ends mixed up is still read, so that it can be checked.
            lower, upper = sorted((span[AnswerField.LOW], span[AnswerField.HIGH]))
        return Trait(
            trait_name=estimated.trait_name,
            value=Trait.closed_range(lower=lower, upper=upper),
            origin=Origin.ESTIMATED,
        )

    # %% what cannot be right

    @called_positionally
    def can_be_kept(self, about: str, data: Any) -> bool:
        """
        :param data: An answer from a file. It may lack what others knew at that time.
        :return: Whether it has the agreed form, and nothing in it is impossible.
        """
        if not isinstance(data, dict):
            return False
        spans = {
            str(each.trait_name): each.schema
            for each in self.estimated_traits
            if each.trait_name in data
        }
        form = record(**{AnswerField.FOUND: one_of(Found)}, **spans)
        if violations(form, data):
            return False
        return data[AnswerField.FOUND] != Found.THING or not self.check(
            about, self.read(about, data)
        )

    @called_positionally
    def check(self, about: str, answer: PhysicalThing) -> list[str]:
        """
        :return: What is wrong with an answer, in sentences for the model.
        """
        problems = [
            f"{each.trait_name} has to be more than 0."
            for each in answer.traits
            if not each.value.lower > 0
        ]
        problems += [
            f"{each.trait_name} cannot be more than {highest:g}."
            for each in answer.traits
            if not each.value.upper <= (highest := each.trait_name.possible_range.upper)
        ]
        if self._is_lighter_when_full(answer=answer):
            problems.append("full_mass cannot be less than empty_mass.")
        inside = answer.inner_radius, answer.inner_height
        if (
            not any(each is NOT_KNOWN for each in inside)
            and len({*map(type, inside)}) > 1
        ):
            problems.append(
                "Either both inner_radius and inner_height are null, or neither is."
            )
        return problems or self._problems_with_contents(answer=answer)

    @staticmethod
    def _is_lighter_when_full(*, answer: PhysicalThing) -> bool:
        """
        :return: Whether both masses were given and do not go together.
        """
        empty, full = answer.empty_mass, answer.full_mass
        if not (isinstance(empty, Trait) and isinstance(full, Trait)):
            return False
        return (
            full.value.lower < empty.value.lower or full.value.upper < empty.value.upper
        )

    def _problems_with_contents(self, *, answer: PhysicalThing) -> list[str]:
        """
        :return: What is wrong if the contents would be too heavy for the inside, which
            also finds numbers in a wrong unit.
        """
        inside = answer.inner_radius, answer.inner_height
        masses = answer.empty_mass, answer.full_mass
        if not all(isinstance(each, Trait) for each in (*inside, *masses)):
            return []
        radius, height = answer.inner_radius.value, answer.inner_height.value
        largest_volume = math.pi * radius.upper**2 * height.upper
        contents = answer.full_mass.value.lower - answer.empty_mass.value.upper
        if contents <= self.densest_contents * largest_volume:
            return []
        return [
            f"The contents weigh at least {contents:.3g} kg, but only "
            f"{largest_volume * 1000:.3g} litres go into it."
        ]
