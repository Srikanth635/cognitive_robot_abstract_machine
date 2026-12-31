"""
The five questions that a language model is asked.

How they are put, what form an answer has, and what cannot be right in it, is laid down
here. What it says is up to the model. None of it names a thing, an action or a system:
all of these come in with the step.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from kr_systems.knowledge_core import NUMBER, TEXT, Contract, Statement, list_of, one_of, record
from typing_extensions import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from kr_systems.coordinator_oo.parts import Open, Option, Reading, Said, WorldQuestion
from kr_systems.coordinator_oo.words import (
    NoSingleOption,
    NothingFits,
    OfWhich,
    Requirement,
    Says,
    YesOrNoAnswer,
)

if TYPE_CHECKING:
    from kr_systems.coordinator_oo.experience import FailedValue, KnownGap
    from kr_systems.coordinator_oo.step import Step


# %% what all of them have in common


def listed(lines: Iterable[str]) -> str:
    """
    :return: One line for each, as a list.
    """
    return "\n".join(f"- {each}" for each in lines)


def labelled(some: Mapping[str, Any]) -> str:
    """
    :return: One line for each, behind its label.
    """
    return "\n".join(f"{label}: {each}" for label, each in some.items())


class AboutAStep[About, Answer](Contract[About, Answer], ABC):
    """
    A question that comes up while a step is prepared.
    """

    task = (
        "You coordinate several knowledge systems of a household robot. You have no "
        "knowledge of households yourself, and only go by what is given here."
    )
    attempts = 3

    @abstractmethod
    def step_behind(self, *, about: About) -> Step:
        """
        :return: The step that the question is about.
        """

    def background(self, about: About) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        step = self.step_behind(about=about)
        things = (f"{role}: {thing}" for role, thing in step.things.items())
        return {"step": step.words, "things": listed(things)}


# %% what to ask, and what has to come of it


class WhatToAsk(AboutAStep["Step", dict[str, Any]]):
    """
    Which system is asked what, whose field each one is, and what the step has to lead
    to.
    """

    rules = (
        "Under experts there is each open field exactly once, with the one system that "
        "is for that sort of question. Go only by what each system says that it is for. "
        "Others that have something to say about it too are only asked, under questions.",
        "If there are options to choose from, the expert is the system whose answer "
        "tells them apart and says which to take. One that would say the same whichever "
        "is taken is not.",
        "For a way of doing it, the expert is the system whose answer tells whether it "
        "is needed: the one that knows of what it prevents, or of the event that it "
        "waits for.",
        "For every open field there has to be a question to its expert with that field, "
        "also if the same is asked for another field already. Ask others too if what "
        "they are for could speak against something or change how it is done.",
        "Write down what the world has to look like after the step for it to count as "
        "done well, before anybody acts. Go through everything that can be looked up one "
        f"by one. {Requirement.SO} means that the step has failed if it is not so at the "
        f"end. {Requirement.NOT_SO} means that the step has failed if it is so at the "
        f"end. {Requirement.EITHER_WAY} means that the step can have been done well "
        "whether it is so or not, also if it will usually come out one way. Something "
        f"the step is not about is {Requirement.EITHER_WAY}, unless it would be damage.",
    )

    def step_behind(self, *, about: Step) -> Step:
        return about

    def subject(self, about: Step) -> str:
        return f"what to ask for {about.name}"

    def background(self, about: Step) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        systems = []
        for each in about.experts:
            topics = (
                f"    {each.name} / {topic.name}: {topic.words}"
                for topic in each.topics
            )
            systems.append(f"{each.name}: {each.is_for}\n" + "\n".join(topics))
        return super().background(about) | {
            "open_fields": listed(each.description for each in about.fields),
            "systems": listed(systems),
            "what_can_be_looked_up_afterwards": listed(
                each.name for each in about.open_measures
            ),
        }

    def request(self, about: Step) -> str:
        return (
            "Say which system is the expert for each open field, what to ask which "
            "system for which field, and what has to be so afterwards."
        )

    def schema(self, about: Step) -> dict[str, Any]:
        fields = one_of(each.name for each in about.fields)
        topics = one_of(
            f"{each.name} / {topic.name}"
            for each in about.experts
            for topic in each.topics
        )
        measures = [each.name for each in about.open_measures]
        return record(
            experts=list_of(
                field=fields,
                system=one_of(each.name for each in about.experts),
                because=TEXT,
            ),
            questions=list_of(field=fields, ask=topics, question=TEXT),
            afterwards=list_of(
                what=one_of(measures) if measures else TEXT,
                because=TEXT,
                has_to_be=one_of(Requirement),
            ),
        )

    def read(self, about: Step, data: Any) -> dict[str, Any]:
        return data

    def check(self, about: Step, answer: dict[str, Any]) -> list[str]:
        """
        :return: What is wrong with an answer, in sentences for the model.
        """
        return [
            *self._problems_with_experts(about=about, answer=answer),
            *self._problems_with_afterwards(about=about, answer=answer),
        ]

    @staticmethod
    def _problems_with_experts(*, about: Step, answer: Mapping[str, Any]) -> list[str]:
        """
        :return: Which fields do not have one expert that is asked about them.
        """
        named = [each["field"] for each in answer["experts"]]
        problems = [
            f"{each.name} needs exactly one expert, and has {named.count(each.name)}."
            for each in about.fields
            if named.count(each.name) != 1
        ]
        for each in answer["experts"]:
            is_asked = any(
                asked["field"] == each["field"]
                and asked["ask"].startswith(f"{each['system']} / ")
                for asked in answer["questions"]
            )
            if not is_asked:
                problems.append(
                    f"{each['system']} is the expert for {each['field']}, and is not "
                    f"asked anything about it."
                )
        return problems

    @staticmethod
    def _problems_with_afterwards(
        *, about: Step, answer: Mapping[str, Any]
    ) -> list[str]:
        """
        :return: What is not said once of what can be looked up.
        """
        looked_up = [each["what"] for each in answer["afterwards"]]
        problems = [
            f"{each.name!r} is missing under afterwards."
            for each in about.open_measures
            if each.name not in looked_up
        ]
        is_anything_known = len(about.open_measures) < len(about.measures)
        if not is_anything_known and all(
            each["has_to_be"] == Requirement.EITHER_WAY for each in answer["afterwards"]
        ):
            problems.append(
                "Nothing is said about what has to be so afterwards, so nobody could tell "
                "whether it went well."
            )
        problems += [
            f"{each!r} is there twice under afterwards."
            for each in dict.fromkeys(looked_up)
            if looked_up.count(each) > 1
        ]
        return problems


# %% what nobody has thought of


@dataclass(frozen=True, kw_only=True)
class GapsOfStep:
    """
    What did not come out in steps like this one, and nobody could tell why.
    """

    step: Step
    """
    The step that is prepared now.
    """

    gaps: Mapping[str, KnownGap]
    """
    What did not come out, by the name of the measure that looks it up.
    """


class WhatIsMissing(AboutAStep[GapsOfStep, dict[str, Any]]):
    """
    Whether a result that did not come out was needed at all, and if so, what has to be
    asked for it that was not.
    """

    rules = (
        "Each result was looked up after steps like this one that were carried out, and "
        "was not as it had been written down before. Nothing that was relied on has "
        "turned out wrong.",
        f"Say of each result once more how it has to be after the step. "
        f"{Requirement.EITHER_WAY} means that the step can have been done well whether "
        f"it is so or not. Never say that only because it did not come out: it has to be "
        f"something that this step is not about, and no damage.",
        "Under questions there is what has to be asked besides, so that it comes out the "
        "next time. Only ask what a system is for. If no system can help, ask nothing.",
    )

    def step_behind(self, *, about: GapsOfStep) -> Step:
        return about.step

    def subject(self, about: GapsOfStep) -> str:
        return f"what is missing for {about.step.name}"

    def background(self, about: GapsOfStep) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        systems = (
            f"{each.name} / {topic.name}: {topic.words}"
            for each in about.step.experts
            for topic in each.topics
        )
        return super().background(about) | {
            "open_fields": listed(each.description for each in about.step.fields),
            "systems": listed(systems),
            "what_did_not_come_out": listed(
                f"{name} ({each.times} times). Seen: {each.because}"
                for name, each in about.gaps.items()
            ),
        }

    def request(self, about: GapsOfStep) -> str:
        return "Say of each result how it has to be, and what has to be asked besides."

    def schema(self, about: GapsOfStep) -> dict[str, Any]:
        topics = one_of(
            f"{each.name} / {topic.name}"
            for each in about.step.experts
            for topic in each.topics
        )
        return record(
            results=list_of(
                what=one_of(about.gaps),
                because=TEXT,
                has_to_be=one_of(Requirement),
            ),
            questions=list_of(
                field=one_of(each.name for each in about.step.fields),
                ask=topics,
                question=TEXT,
            ),
        )

    def read(self, about: GapsOfStep, data: Any) -> dict[str, Any]:
        return data

    def check(self, about: GapsOfStep, answer: dict[str, Any]) -> list[str]:
        """
        :return: What is wrong with an answer, in sentences for the model.
        """
        named = [each["what"] for each in answer["results"]]
        return [
            f"{each!r} has to be there exactly once under results."
            for each in about.gaps
            if named.count(each) != 1
        ]


# %% what an answer means here


@dataclass(frozen=True, kw_only=True)
class Unread:
    """
    Statements that do not say themselves what they mean for the options.
    """

    step: Step
    """
    The step that they were made for.
    """

    said: Mapping[str, Said]
    """
    The statements, by their labels.
    """

    targets: Sequence[str] = ()
    """
    What they are held against: the names of options, numbers and ways. Without any, that
    is everything that is open.
    """

    whose: str = ""
    """
    The system that they are all from, if they are read for each system by itself.
    """

    def select_targets[Named: Open | Option](
        self, *, among: Iterable[Named]
    ) -> list[Named]:
        """
        :return: Those that the statements are held against.
        """
        return [each for each in among if not self.targets or each.name in self.targets]

    @property
    def options(self) -> list[Option]:
        """
        The options that the statements are held against.
        """
        return self.select_targets(among=self.step.options)

    @property
    def manners(self) -> list[Open]:
        """
        The numbers and ways that the statements are held against.
        """
        return self.select_targets(among=(*self.step.numbers, *self.step.ways))


@dataclass(kw_only=True)
class WhatWasRead:
    """
    What a model made of statements.
    """

    readings: list[Reading]
    """
    What each means for an option, a number or a way.
    """

    nothing_to_mind: dict[str, str]
    """
    By name, why nothing is to be minded for the other numbers and ways.
    """


class WhatItMeans(AboutAStep[Unread, WhatWasRead]):
    """
    What statements mean for the options and numbers of this step.
    """

    rules = (
        "Go only by what a statement says itself, together with the facts. If you know "
        "better, leave it out.",
        f"{Says.FOR} or {Says.AGAINST} is about an option: the statement makes a "
        "difference between this option and others. A statement that holds for every "
        "option alike is not against any.",
        f"{Says.TAKE_CARE} is about a number: the statement says something that this "
        "number brings about or prevents. Name every number that it concerns. It is "
        "never about an option.",
        f"For a way of doing it, {Says.FOR} means that the statement asks for what it "
        "does, warns of something that it prevents, or describes an event as the end of "
        f"a movement that it waits for. {Says.AGAINST} means that it would get in the way "
        "of what the statement asks for. Go through the ways one by one, and hold each "
        "against every statement.",
        "Leave out statements that mean nothing for an open field.",
        "Go through the numbers one by one. Think of what a statement warns of, and "
        "whether this number being too high or too low could bring that about. A number "
        "or a way that no statement concerns goes under nothing_to_mind, with the "
        "reason. If in doubt whether a statement concerns it, it does. If the reason is "
        "about statements that warn of something, then these concern it, and what they "
        "mean for it is a reading.",
        "is_warned_of is yes if a statement warns of anything that this number or way "
        "could bring about or prevent. Then it belongs in readings instead.",
        "cannot_be_undone is yes only if the statement warns of damage that nobody can "
        "put right again, such as something that is broken or somebody who is hurt. What "
        "can be wiped up or set upright again can be undone, unless "
        "what_counts_as_damage says otherwise.",
        "comes_from_this_option is yes only if the statement or a fact says of this very "
        "option that the harm follows from taking it. It is no for a danger of the "
        "action as such, which would be there with other options too, or which goes away "
        "if it is done with care.",
        "would_show is what one could look up afterwards to tell whether the statement "
        "was right, if there is such a thing.",
    )

    def step_behind(self, *, about: Unread) -> Step:
        return about.step

    def subject(self, about: Unread) -> str:
        whose = f", as {about.whose} says it" if about.whose else ""
        return f"what it means for {about.step.name}{whose}"

    def background(self, about: Unread) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        step = about.step
        numbers = about.select_targets(among=step.numbers)
        ways = about.select_targets(among=step.ways)
        also = step.coordinator.counts_as_damage
        damage = {"what_counts_as_damage": also} if also else {}
        return (
            super().background(about)
            | damage
            | {
                "options": listed(each.description for each in about.options),
                "numbers": listed(each.description for each in numbers),
                "ways_of_doing_it": listed(each.description for each in ways),
                "facts": labelled(step.facts_by_label),
                "statements": labelled(
                    {label: each.description for label, each in about.said.items()}
                ),
                "what_can_be_looked_up_afterwards": listed(
                    each.name for each in step.measures
                ),
                "what_went_wrong_before": listed(step.went_wrong),
            }
        )

    def request(self, about: Unread) -> str:
        return (
            "Say what each statement means for which option, number or way of doing it."
        )

    def schema(self, about: Unread) -> dict[str, Any]:
        measures = [each.name for each in about.step.measures]
        manners = [each.name for each in about.manners]
        return record(
            readings=list_of(
                statement=one_of(about.said),
                about=one_of([*(each.name for each in about.options), *manners]),
                says=one_of(Says),
                cannot_be_undone=one_of(YesOrNoAnswer),
                comes_from_this_option=one_of(YesOrNoAnswer),
                would_show=one_of([*measures, NothingFits.NOTHING]),
                because=TEXT,
            ),
            nothing_to_mind=list_of(
                about=one_of(manners or [NothingFits.NOTHING]),
                is_warned_of=one_of(YesOrNoAnswer),
                because=TEXT,
            ),
        )

    def read(self, about: Unread, data: Any) -> WhatWasRead:
        """
        If something warns of what a number or a way could prevent, that is no reason to
        leave it out.
        """
        options = {each.name for each in about.step.options}
        found = {}
        for each in data["readings"]:
            says = self._meant(about=about, name=each["about"], says=Says(each["says"]))
            said = about.said[each["statement"]]
            is_no_option = said.is_whatever_is_taken and each["about"] in options
            if says is None or is_no_option:
                continue
            nothing = each["would_show"] == NothingFits.NOTHING
            found[each["statement"], each["about"], says] = Reading(
                said=said,
                about=each["about"],
                says=says,
                cannot_be_undone=each["cannot_be_undone"] == YesOrNoAnswer.YES,
                is_certain=each["comes_from_this_option"] == YesOrNoAnswer.YES,
                would_show=None if nothing else each["would_show"],
                because=each["because"],
            )
        free = {
            each["about"]: each["because"]
            for each in data["nothing_to_mind"]
            if each["is_warned_of"] == YesOrNoAnswer.NO
        }
        return WhatWasRead(readings=[*found.values()], nothing_to_mind=free)

    @staticmethod
    def _meant(*, about: Unread, name: str, says: Says) -> Says | None:
        """
        A model often takes the wrong one of the three words, although it is plain what
        it can only mean: a number is not for or against anything but wants care, and a
        way that a statement asks to take care with is asked for.

        :param name: The option, number or way.
        :return: What is meant; none if it is to take care with an option, since that
            does not speak against the option.
        """
        if name in {each.name for each in about.step.numbers}:
            return Says.TAKE_CARE
        if says is not Says.TAKE_CARE:
            return says
        is_option = name in {each.name for each in about.step.options}
        return None if is_option else Says.FOR

    def check(self, about: Unread, answer: WhatWasRead) -> list[str]:
        """
        :return: What is wrong with an answer, in sentences for the model.
        """
        labels = {id(said): label for label, said in about.said.items()}
        return [
            *self._contradictions(answer=answer, labels=labels),
            *self._forgotten(about=about, answer=answer),
            *self._reasons_that_are_readings(about=about, answer=answer, labels=labels),
        ]

    @staticmethod
    def _contradictions(*, answer: WhatWasRead, labels: Mapping[int, str]) -> list[str]:
        """
        :param labels: The labels of the statements, by their identity.
        :return: What is read as speaking both for something and against it.
        """
        pairs = [
            f"{labels[id(each.said)]} about {each.about}" for each in answer.readings
        ]
        return [
            f"{pair} is there twice, once {Says.FOR} it and once {Says.AGAINST}."
            for number, pair in enumerate(pairs)
            if pair in pairs[:number]
        ]

    @staticmethod
    def _forgotten(*, about: Unread, answer: WhatWasRead) -> list[str]:
        """
        :return: The numbers and ways that nothing is said about, or two things.
        """
        concerned = {each.about for each in answer.readings}
        names = sorted({each.name for each in about.manners})
        missing = [
            f"{each} is neither in any reading nor under nothing_to_mind with nothing "
            f"that warns of it. If a statement warns of what it could prevent, say so in "
            f"readings."
            for each in names
            if each not in concerned and each not in answer.nothing_to_mind
        ]
        doubled = [
            f"{each} is under nothing_to_mind, and there is a reading about it."
            for each in names
            if each in concerned and each in answer.nothing_to_mind
        ]
        return [*missing, *doubled]

    @staticmethod
    def _reasons_that_are_readings(
        *, about: Unread, answer: WhatWasRead, labels: Mapping[int, str]
    ) -> list[str]:
        """
        A statement that means nothing for anything can be named as the reason.

        :param labels: The labels of the statements, by their identity.
        :return: The ways that are left out because of a statement that warns of
            something.
        """
        ways = {each.name for each in about.select_targets(among=about.step.ways)}
        read = {labels[id(each.said)] for each in answer.readings}
        problems = []
        for name, because in answer.nothing_to_mind.items():
            mentioned = dict.fromkeys(re.findall(r"\bs\d+\b", because))
            named = [each for each in mentioned if each in read]
            if name in ways and named:
                problems.append(
                    f"{name} is under nothing_to_mind, but the reason is about "
                    f"{', '.join(named)}. Say in readings what they mean for it: "
                    f"{Says.FOR} if they warn of what it prevents."
                )
        return problems


# %% which number fits


@dataclass(frozen=True, kw_only=True)
class Cared:
    """
    The numbers of a step, with what has to be minded for each.
    """

    step: Step
    """
    The step that they belong to.
    """

    cares: Mapping[str, Mapping[str, Reading]]
    """
    By the name of the number, and by the label of the statement.
    """

    failures: Mapping[str, Sequence[FailedValue]] = field(default_factory=dict)
    """
    By the name of the number, what was taken for it and is not to be taken again.
    """

    failures_elsewhere: Mapping[str, Sequence[FailedValue]] = field(
        default_factory=dict
    )
    """
    By the name of the number, what else is known to have failed. It may still be right
    here.
    """


class WhichNumber(AboutAStep[Cared, dict[str, Mapping[str, Any]]]):
    """
    The numbers that keep to everything that is to be minded.
    """

    rules = (
        "Stay within the range. It is what the robot can do.",
        "What is listed for a number warns of something that this number can bring about, "
        "also if it does not say which number would be right. If too much of it brings "
        "that about, the usual number does not keep to it, and a clearly lower one does. "
        "If too little of it does, it is the other way round.",
        "If two statements pull into different directions, look for a number that keeps "
        "to both. Only if there is none, say under cannot_keep which one would not be "
        "kept.",
        "Every statement that is listed for a number belongs either under keeps or under "
        "cannot_keep.",
        "Do not go slower than the statements ask for, since the robot has other things "
        "to do.",
    )

    def step_behind(self, *, about: Cared) -> Step:
        return about.step

    def subject(self, about: Cared) -> str:
        return f"numbers for {about.step.name}"

    def background(self, about: Cared) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        step = about.step
        lines = []
        for each in step.numbers:
            if each.name not in about.cares:
                continue
            lines.append(each.description)
            lines += [
                f"    {label}: {reading.said.description} [{reading.because}]"
                for label, reading in about.cares[each.name].items()
            ]
        return super().background(about) | {
            "numbers": "\n".join(lines),
            "facts": labelled(step.facts_by_label),
            "what_went_wrong_before": listed(step.went_wrong),
            **self._failures(about=about),
        }

    @staticmethod
    def _failures(*, about: Cared) -> dict[str, str]:
        """
        :return: By heading, which numbers have failed; nothing if none has.
        """
        ruled_out = [
            f"{each}. So {each.rather} is needed, clearly apart from it"
            for some in about.failures.values()
            for each in some
        ]
        elsewhere = [
            f"{each}, when the robot was to {each.situation.task or 'do something else'}"
            for some in about.failures_elsewhere.values()
            for each in some
        ]
        found = {
            "numbers_that_failed_in_this_step": ruled_out,
            "numbers_that_failed_elsewhere_and_may_be_right_here": elsewhere,
        }
        return {name: listed(some) for name, some in found.items() if some}

    def request(self, about: Cared) -> str:
        return "Say which number to take for each, and which statements it keeps to."

    def schema(self, about: Cared) -> dict[str, Any]:
        labels = dict.fromkeys(label for some in about.cares.values() for label in some)
        some = {"type": "array", "items": one_of(labels)}
        return record(
            numbers=list_of(
                name=one_of(about.cares),
                number=NUMBER,
                keeps=some,
                cannot_keep=some,
                because=TEXT,
            )
        )

    def read(self, about: Cared, data: Any) -> dict[str, Mapping[str, Any]]:
        return {each["name"]: each for each in data["numbers"]}

    def check(self, about: Cared, answer: dict[str, Mapping[str, Any]]) -> list[str]:
        """
        :return: What is wrong with an answer, in sentences for the model.
        """
        problems = [
            f"There is no number for {name}."
            for name in about.cares
            if name not in answer
        ]
        numbers = {each.name: each for each in about.step.numbers}
        for name, each in answer.items():
            number, cares = numbers[name], about.cares[name]
            if not number.low <= each["number"] <= number.high:
                problems.append(
                    f"{name} has to be from {number.low:g} to {number.high:g}, not "
                    f"{each['number']:g}."
                )
            problems += [
                f"{name} cannot be {each['number']:g}, since {failure}. Take "
                f"{failure.rather}, clearly apart from it."
                for failure in about.failures.get(name, ())
                if failure.rules_out(number=each["number"])
            ]
            if sorted([*each["keeps"], *each["cannot_keep"]]) != sorted(cares):
                problems.append(
                    f"For {name}, each of {', '.join(cares)} has to be exactly once under "
                    f"keeps or cannot_keep, and nothing else."
                )
        return problems


# %% what to do when nothing else decides


@dataclass(frozen=True, kw_only=True)
class StillOpen:
    """
    Options between which neither the world, nor a warning, nor the expert has decided.
    """

    step: Step
    """
    The step that they belong to.
    """

    field: Open
    """
    What is open.
    """

    left: Sequence[Option]
    """
    The options that can still be taken.
    """

    said: Mapping[str, Statement]
    """
    By label, what can be named as a reason.
    """

    is_any_good: bool = False
    """
    Whether somebody speaks for each of them, so that it is all right to take any if
    nothing tells them apart.
    """

    can_be_asked: Sequence[WorldQuestion] = ()
    """
    What can be looked up in the world before one is taken.
    """


class WhatIsLeft(AboutAStep[StillOpen, dict[str, Any]]):
    """
    Which of the options that are left to take, and why.
    """

    most_to_look_up = 4
    """
    How many questions to the world a model can pick at a time, so that it picks what it
    needs, and not everything.
    """

    rules = (
        f"Choose one of the options, or {NoSingleOption.NONE.value!r} if what is given "
        "speaks against all of them or for none.",
        "The reason has to follow from the statements and facts that you name under "
        "rests_on. What you know yourself does not count.",
        "If you would have to know something that nobody has said, write it as a question "
        "under missing. Leave that empty otherwise.",
        "If one of the known questions to the world would tell it, name that question "
        "under look_up instead, with what it is to be asked of. You are then asked once "
        f"more, together with the answers. Ask it of {OfWhich.EVERY_OPTION.value!r} if the "
        "options are to be held against each other or any of them could be the one, so "
        "that none is forgotten. Name only what could change which one to take, "
        f"and at most {most_to_look_up}. Leave it empty if what is given is enough.",
        "That more systems say the same makes it no truer.",
        "What only a language model says is a guess. Hold it against what is said of the "
        "thing itself, above all under things. If they do not fit together, look for an "
        "option that fits better.",
        "That an option is usual does not help if something given says that it does not "
        "work this time. That nobody speaks against an option does not make it a good "
        "one: something given has to show that it does for what is wanted.",
        f"{NoSingleOption.ANY.value!r} can only be chosen if it is offered. It is for "
        "options that all are good and that nothing given tells apart. That is no reason "
        f"to choose {NoSingleOption.NONE.value!r}.",
    )

    def step_behind(self, *, about: StillOpen) -> Step:
        return about.step

    def subject(self, about: StillOpen) -> str:
        return f"what is left for {about.field.name} of {about.step.name}"

    def background(self, about: StillOpen) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        failed = (f"{each.name}: {why}" for each in about.left for why in each.failed)
        said = {
            label: each.description if isinstance(each, Said) else str(each)
            for label, each in about.said.items()
        }
        return super().background(about) | {
            "open_field": about.field.description,
            "options_left": listed(each.description for each in about.left),
            "known_questions_to_the_world": listed(
                f"{each.name} (can be asked of: {'; '.join(each.about)})"
                for each in about.can_be_asked
            ),
            "statements_and_facts": labelled(said),
            "tries_that_failed": listed(failed),
            "what_went_wrong_before": listed(about.step.went_wrong),
        }

    def request(self, about: StillOpen) -> str:
        return f"Say which one to take for {about.field.name}."

    def schema(self, about: StillOpen) -> dict[str, Any]:
        choices = [each.name for each in about.left]
        if about.is_any_good:
            choices.append(NoSingleOption.ANY)
        looking_up = {}
        if about.can_be_asked:
            names = [name for each in about.can_be_asked for name in each.about]
            if any(each.name in names for each in about.left):
                names.insert(0, OfWhich.EVERY_OPTION)
            looking_up["look_up"] = list_of(
                question=one_of(each.name for each in about.can_be_asked),
                of=one_of(dict.fromkeys(names)),
            )
        return record(
            choice=one_of([*choices, NoSingleOption.NONE]),
            because=TEXT,
            rests_on={"type": "array", "items": one_of(about.said)},
            missing=TEXT,
            **looking_up,
        )

    def read(self, about: StillOpen, data: Any) -> dict[str, Any]:
        return data

    def check(self, about: StillOpen, answer: dict[str, Any]) -> list[str]:
        """
        :return: What is wrong with an answer, in sentences for the model.
        """
        if answer.get("look_up"):
            return self._problems_with_looking_up(about=about, answer=answer)
        if answer["choice"] == NoSingleOption.NONE:
            return []
        if not answer["rests_on"]:
            return [
                "Nothing is named under rests_on, so the choice would rest on nothing "
                "that anybody said."
            ]
        if answer["choice"] == NoSingleOption.ANY:
            return []
        named = (about.said[label] for label in answer["rests_on"])
        if any(each.option in (None, answer["choice"]) for each in named):
            return []
        return [f"Nothing that is named under rests_on is about {answer['choice']}."]

    @classmethod
    def _problems_with_looking_up(
        cls, *, about: StillOpen, answer: Mapping[str, Any]
    ) -> list[str]:
        """
        :return: What cannot be asked of the world like that.
        """
        left = {each.name for each in about.left}
        possible = {
            each.name: [
                *each.about,
                *([OfWhich.EVERY_OPTION] if left & {*each.about} else []),
            ]
            for each in about.can_be_asked
        }
        problems = [
            f"{each['question']!r} cannot be asked of {each['of']}, only of "
            f"{'; '.join(possible[each['question']])}."
            for each in answer["look_up"]
            if each["of"] not in possible[each["question"]]
        ]
        if len(answer["look_up"]) > cls.most_to_look_up:
            problems.append(
                f"There are {len(answer['look_up'])} questions under look_up, and at "
                f"most {cls.most_to_look_up} are possible."
            )
        return problems
