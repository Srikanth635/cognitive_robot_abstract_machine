"""
How a field that an action leaves open is settled: by the world, a warning, the expert,
and only then by reasoning.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field

from kr_systems.knowledge_core import NOT_KNOWN, Statement
from typing_extensions import TYPE_CHECKING, Any, Mapping, Sequence

from kr_systems.coordinator_oo.failing import AnotherNumber
from kr_systems.coordinator_oo.parts import (
    Decision,
    Fact,
    Open,
    OpenChoice,
    OpenNumber,
    OpenWay,
    Option,
    Picked,
    Reading,
)
from kr_systems.coordinator_oo.questions import Cared, StillOpen, WhatIsLeft, WhichNumber
from kr_systems.coordinator_oo.structure import Structure
from kr_systems.coordinator_oo.words import By, NoSingleOption, OfWhich, Says

if TYPE_CHECKING:
    from kr_systems.coordinator_oo.experience import FailedValue
    from kr_systems.coordinator_oo.step import Step


# %% what comes back from reasoning


@dataclass(kw_only=True)
class ReasonedChoice:
    """
    What a language model said of the options that were left, now or in an earlier step.
    """

    choice: str
    """
    The name of an option, or one of :class:`~kr_systems.coordinator_oo.words.NoSingleOption`.
    """

    because: str
    """
    The reason, in a sentence.
    """

    missing: str
    """
    What one would have to know besides, or nothing.
    """

    rests_on: list[Statement]
    """
    The statements and facts that the reason follows from.
    """

    said_by: str | None
    """
    The model that said it.
    """

    is_known: bool
    """
    Whether it is from an earlier step, and nobody was asked now.
    """

    to_look_up: list[Picked] = field(default_factory=list)
    """
    What is to be asked of the world before this counts.
    """


@dataclass(kw_only=True)
class ReasonedNumber:
    """
    What a language model said of a number that is open, now or in an earlier step.
    """

    number: float
    """
    The number itself.
    """

    because: str
    """
    The reason, in a sentence.
    """

    keeps: list[str]
    """
    The labels of the statements that the number keeps to.
    """

    cannot_keep: list[str]
    """
    The labels of the statements that it cannot keep to.
    """

    said_by: str | None
    """
    The model that said it.
    """

    is_known: bool = False
    """
    Whether it is from an earlier step, and nobody was asked now.
    """

    @classmethod
    def from_json(
        cls, *, data: Mapping[str, Any], said_by: str | None
    ) -> ReasonedNumber:
        """
        :param data: One number in the answer to
            :class:`~kr_systems.coordinator_oo.questions.WhichNumber`.
        :param said_by: The model that gave the answer.
        :return: The same as an object.
        """
        return cls(
            number=data["number"],
            because=data["because"],
            keeps=data["keeps"],
            cannot_keep=data["cannot_keep"],
            said_by=said_by,
        )


# %% settling one field


@dataclass(kw_only=True)
class SettlingField(ABC):
    """
    Settles one field that the action of a step leaves open.
    """

    step: Step
    """
    The step that the field belongs to.
    """

    open_field: Open
    """
    The field that is settled.
    """

    @abstractmethod
    def decide(self) -> Decision:
        """
        :return: What is decided for the field, also if that is nothing.
        """

    @property
    def usual_expert(self) -> str | None:
        """
        The name of the system whose field it is, if anybody could say.
        """
        return self.step.usual_expert.get(self.open_field.name)

    @property
    def sort_of_question(self) -> str:
        """
        The sort of question, for which trust is learned.
        """
        return self.step.sort_of_question(field_name=self.open_field.name)

    @property
    def listened_to(self) -> list[str]:
        """
        The expert, behind whoever has earned to come first.

        Nobody else decides: what the others say is for reasoning.
        """
        usual = self.usual_expert
        if usual is None:
            return []
        order = self.step.coordinator.trust.order_of_systems(
            names=[each.name for each in self.step.experts],
            usual=usual,
            sort=self.sort_of_question,
        )
        return order[: order.index(usual) + 1]

    def reason(self, *, asked: StillOpen) -> ReasonedChoice | None:
        """
        Finds out what follows for the options that are left. If something about the
        world is to be known for it that somebody can answer at once, it is looked up,
        and then it is found out once more.

        :param asked: What is left, and what was said and seen of it.
        :return: What a model says, or said when the same was left before; none if
            nobody could say.
        """
        asked = dataclasses.replace(
            asked, can_be_asked=self.step.questions_about(left=asked.left)
        )
        answer = self._reason_once(asked=asked)
        if answer is None or not answer.to_look_up:
            return answer
        found = self.step.look_up(picked=answer.to_look_up, said_by=answer.said_by)
        with_answers = dataclasses.replace(
            asked, said={**asked.said, **found}, can_be_asked=()
        )
        return self._reason_once(asked=with_answers)

    def _reason_once(self, *, asked: StillOpen) -> ReasonedChoice | None:
        """
        Tries of this step that failed are not known from before, so with them a model
        is asked in any case.

        :param asked: What is left, and what was said and seen of it.
        :return: What a model says, or said when the same was left before; none if
            nobody could say.
        """
        can_be_known = not any(each.failed for each in asked.left)
        if can_be_known and (known := self._known_choice(asked=asked)) is not None:
            return known
        coordinator = self.step.coordinator
        answer = coordinator.put(contract=WhatIsLeft(), about=asked)
        if answer is None:
            return None
        if can_be_known:
            self._keep_choice(asked=asked, answer=answer)
        return ReasonedChoice(
            choice=answer["choice"],
            because=answer["because"],
            missing=answer["missing"],
            rests_on=[asked.said[label] for label in answer["rests_on"]],
            said_by=coordinator.model_name,
            is_known=False,
            to_look_up=self._picked(asked=asked, answer=answer),
        )

    def _picked(self, *, asked: StillOpen, answer: Mapping[str, Any]) -> list[Picked]:
        """
        Of two options that are just alike, what is to be known of one is to be known
        of both, since nobody could tell later which of them it was.

        :return: The questions to the world that a model has picked.
        """
        named = [
            Picked(question_name=each["question"], about=name)
            for each in answer.get("look_up", ())
            for name in (
                [option.name for option in asked.left]
                if each["of"] == OfWhich.EVERY_OPTION
                else [each["of"]]
            )
        ]
        named = [each for each in named if each in self._possible(asked=asked)]
        structures = {self.step.asked_of_world(picked=each) for each in named} - {None}
        return [
            each
            for each in self._possible(asked=asked)
            if each in named or self.step.asked_of_world(picked=each) in structures
        ]

    @staticmethod
    def _possible(*, asked: StillOpen) -> list[Picked]:
        """
        :return: Everything that can be picked.
        """
        return [
            Picked(question_name=each.name, about=name)
            for each in asked.can_be_asked
            for name in each.about
        ]

    def _known_choice(self, *, asked: StillOpen) -> ReasonedChoice | None:
        """
        :return: What was said when the same was left before, and the same had been said
            and seen of it.
        """
        left, minded = (
            self._left_as_targets(asked=asked),
            self._said_as_structures(asked=asked),
        )
        known = self.step.coordinator.experience.choice(
            step=self.step, left=[*left.values()], minded=[*minded.values()]
        )
        if known is None:
            return None
        possible = {
            each: self.step.asked_of_world(picked=each)
            for each in self._possible(asked=asked)
        }
        if not {*known.to_look_up} <= {*possible.values()}:
            return None
        same = (name for name, each in left.items() if each == known.chosen)
        return ReasonedChoice(
            choice=(
                NoSingleOption.ANY
                if known.is_any_as_good
                else next(same, NoSingleOption.NONE)
            ),
            because=known.because,
            missing=known.missing,
            rests_on=[
                asked.said[label]
                for label, each in minded.items()
                if each in known.rests_on
            ],
            said_by=known.said_by,
            is_known=True,
            to_look_up=[
                each for each, asks in possible.items() if asks in known.to_look_up
            ],
        )

    def _keep_choice(self, *, asked: StillOpen, answer: Mapping[str, Any]) -> None:
        """
        Keeps what a model has just said for later steps.
        """
        left, minded = (
            self._left_as_targets(asked=asked),
            self._said_as_structures(asked=asked),
        )
        rests_on = (minded[label] for label in answer["rests_on"])
        to_look_up = (
            self.step.asked_of_world(picked=each)
            for each in self._picked(asked=asked, answer=answer)
        )
        self.step.coordinator.experience.keep_choice(
            step=self.step,
            left=[*left.values()],
            minded=[*minded.values()],
            model=self.step.coordinator.model_name,
            chosen=left.get(answer["choice"]),
            is_any_as_good=answer["choice"] == NoSingleOption.ANY,
            rests_on=tuple(each for each in rests_on if each is not None),
            because=answer["because"],
            missing=answer["missing"],
            to_look_up=tuple(dict.fromkeys(to_look_up)),
        )

    def _left_as_targets(self, *, asked: StillOpen) -> dict[str, Structure | None]:
        """
        :return: By name, what the options that are left are as objects.
        """
        return {
            each.name: self.step.target_named(name=each.name, among=asked.field)
            for each in asked.left
        }

    @staticmethod
    def _said_as_structures(*, asked: StillOpen) -> dict[str, Structure | None]:
        """
        :return: By label, what was said and seen, as it is kept.
        """
        return {label: each.to_structure() for label, each in asked.said.items()}


# %% choosing one of several


@dataclass(kw_only=True)
class Preference:
    """
    What a system that is listened to makes of the options.
    """

    system: str
    """
    The name of the system.
    """

    readings: list[Reading]
    """
    What it said that tells the options apart.
    """


@dataclass(kw_only=True)
class ChoosingOption(SettlingField):
    """
    Chooses one of several options, by leaving out ever more of them.
    """

    open_field: OpenChoice
    """
    What is to be chosen.
    """

    earlier: Decision | None = None
    """
    What was decided before, if this replaces it.
    """

    left: list[Option] = field(init=False)
    """
    The options that can still be chosen.
    """

    left_out: dict[str, list[Statement]] = field(default_factory=dict, init=False)
    """
    By name, the options that were ruled out, and by what.
    """

    preference: Preference | None = field(default=None, init=False)
    """
    What whoever is listened to would take.
    """

    narrowing: Preference | None = field(default=None, init=False)
    """
    What the first one that is listened to, and is only against some, has left out.
    """

    contested: dict[str, list[Reading]] = field(default_factory=dict, init=False)
    """
    By name, the options that are preferred, and what another system says against them.
    """

    is_weighed: bool = field(default=False, init=False)
    """
    Whether everything that is preferred is contested, so that both sides are weighed.
    """

    about: dict[str, list[Reading]] = field(init=False)
    """
    By name, what was read for each option.
    """

    def __post_init__(self) -> None:
        """
        Sorts what was read by the option that it is about.
        """
        self.left = [each for each in self.open_field.options if not each.is_used_up]
        self.about = {each.name: [] for each in self.open_field.options}
        for reading in self.step.readings:
            if reading.about in self.about:
                self.about[reading.about].append(reading)

    def decide(self) -> Decision:
        self._leave_out_what_the_world_rules_out()
        if not self.left:
            return self._decide_that_nothing_is_possible()
        if self.step.not_understood:
            return self._decision(
                chosen=None,
                settled_by=By.NOBODY,
                because=self.step.unread_because,
                rests_on=self.step.not_understood,
            )
        self._leave_out_what_is_warned_of()
        if not self.left:
            return self._decide_that_all_is_warned_of()
        if self._is_the_last_one_good():
            return self._decide_for_the_last_one()
        if self._is_only_one_left_and_uncontested():
            return self._decision(
                chosen=self.left[0],
                settled_by=By.WORLD,
                because="nothing else is left, the world allows it, and nobody speaks "
                "against it",
                rests_on=self._facts_of(option=self.left[0]),
            )
        possible = [*self.left]
        self._follow_who_is_listened_to(possible=possible)
        self._weigh_objections(possible=possible)
        if self._is_the_preference_clear():
            return self._decide_by_preference(possible=possible)
        if len(self.open_field.options) == 1 and not self.about[self.left[0].name]:
            return self._decision(
                chosen=self.left[0],
                settled_by=By.WORLD,
                because="there is nothing else, and nobody speaks against it",
            )
        return self._decide_by_reasoning()

    def _decision(
        self,
        *,
        chosen: Option | None,
        settled_by: By,
        because: str,
        rests_on: Sequence[Statement] = (),
        said_by: str | None = None,
        is_known: bool = False,
    ) -> Decision:
        """
        :return: The decision, with what spoke against it.
        """
        decision = Decision(
            step=self.step,
            field=self.open_field.name,
            chosen=chosen,
            settled_by=settled_by,
            because=because,
            rests_on=[*rests_on],
            left_out=self.left_out,
            earlier=self.earlier,
            said_by=said_by,
            is_known=is_known,
        )
        if chosen is not None:
            decision.is_first_choice = self._is_first_choice(chosen=chosen)
            decision.overruled = [
                reading
                for reading in self.about[chosen.name]
                if reading.says is Says.AGAINST and reading not in decision.rests_on
            ]
            decision.unsure_because = "; ".join(
                f"nobody has seen whether this can happen: {reading.said.words}"
                for reading in self.about[chosen.name]
                if reading.says is Says.AGAINST
                and reading.cannot_be_undone
                and reading.said.is_unseen
            )
        return decision

    # %% the world

    def _leave_out_what_the_world_rules_out(self) -> None:
        """
        Leaves out what is measured not to work now, if nothing can be done about it.
        """
        for option in [*self.left]:
            against = [
                fact
                for fact in self.step.facts
                if fact.option == option.name and fact.rules_out
            ]
            if against:
                self.left_out[option.name] = against
                self.left.remove(option)

    def _decide_that_nothing_is_possible(self) -> Decision:
        """
        :return: That nothing is chosen, since the world allows none of the options.
        """
        tried = [
            f"{each.name} was tried and did not work"
            for each in self.open_field.options
            if each.is_used_up
        ]
        because = "; ".join([*tried, *map(str, self._reasons_for_leaving_out)])
        return self._decision(
            chosen=None,
            settled_by=By.WORLD,
            because=because or "there is nothing to choose from",
            rests_on=self._reasons_for_leaving_out,
        )

    @property
    def _reasons_for_leaving_out(self) -> list[Statement]:
        """
        Everything that has ruled out an option so far.
        """
        return [reason for reasons in self.left_out.values() for reason in reasons]

    # %% warnings

    def _leave_out_what_is_warned_of(self) -> None:
        """
        Leaves out what would do damage that cannot be undone.
        """
        for option in [*self.left]:
            against = [
                each for each in self.about[option.name] if self._forbids(warning=each)
            ]
            if against:
                self.left_out[option.name] = against
                self.left.remove(option)
        taken_back = self._warned_of_although_it_suits() if self.left else []
        self.left = [
            each
            for each in self.open_field.options
            if each in self.left or each in taken_back
        ]
        for option in taken_back:
            del self.left_out[option.name]

    def _forbids(self, *, warning: Reading) -> bool:
        """
        :return: Whether a reading rules out the option that it is about.
        """
        return (
            warning.says is Says.AGAINST
            and warning.cannot_be_undone
            and warning.is_certain
            and not warning.said.is_unseen
            and not self._is_a_matter_of_care(warning=warning)
        )

    def _is_a_matter_of_care(self, *, warning: Reading) -> bool:
        """
        :return: Whether what was said also tells how fast or in which way to do the
            step. Then the harm is kept away by care, whichever option is taken.
        """
        manners = {each.name for each in (*self.step.numbers, *self.step.ways)}
        return any(
            each.said is warning.said
            and each.about in manners
            and each.says in (Says.TAKE_CARE, Says.FOR)
            for each in self.step.readings
        )

    def _warned_of_although_it_suits(self) -> list[Option]:
        """
        Finds what a warning has taken away although a system says of each other option
        itself that it does not suit.

        A warning that a model made of a general statement may take a danger of the
        action for one of the option, so it does not count then.

        :return: The options that are to be weighed again.
        """
        if not self.step.coordinator.weighs_warnings_again:
            return []
        if not all(self._is_spoken_against(option=each) for each in self.left):
            return []
        return [
            each
            for each in self.open_field.options
            if each.name in self.left_out
            and all(isinstance(reason, Reading) for reason in self.left_out[each.name])
            and not self._is_spoken_against(option=each)
        ]

    def _is_spoken_against(self, *, option: Option) -> bool:
        """
        :return: Whether a system says of the option itself that it does not suit.
        """
        return any(
            each.says is Says.AGAINST and each.said.says is Says.AGAINST
            for each in self.about[option.name]
        )

    def _decide_that_all_is_warned_of(self) -> Decision:
        """
        :return: That nothing is chosen, since a warning rules out all that is possible.
        """
        warnings = [
            each for each in self._reasons_for_leaving_out if isinstance(each, Reading)
        ]
        return self._decision(
            chosen=None,
            settled_by=By.CARE,
            because="; ".join(map(str, warnings)),
            rests_on=warnings,
        )

    # %% the last one that is left

    def _is_the_last_one_good(self) -> bool:
        """
        :return: Whether only one option is left, somebody speaks for it, and nobody who
            is listened to speaks against it.
        """
        if len(self.left) != 1 or not self.left_out:
            return False
        readings = self.about[self.left[0].name]
        return any(each.says is Says.FOR for each in readings) and not any(
            each.says is Says.AGAINST and each.expert.name in self.listened_to
            for each in readings
        )

    def _decide_for_the_last_one(self) -> Decision:
        """
        :return: The only option that is left, because of what rules out the others.
        """
        reasons = self._reasons_for_leaving_out
        is_warned_of = any(isinstance(each, Reading) for each in reasons)
        return self._decision(
            chosen=self.left[0],
            settled_by=By.CARE if is_warned_of else By.WORLD,
            because="nothing else is possible: " + "; ".join(map(str, reasons)),
            rests_on=reasons,
        )

    def _is_only_one_left_and_uncontested(self) -> bool:
        """
        :return: Whether there is nothing to choose: the world allows one option only,
            everything that was looked up of it is known, and nobody speaks against it.
            What is left after others were taken may be no good at all, such as the
            floor after the table, so that is still asked about.
        """
        is_any_taken = any(each.is_used_up for each in self.open_field.options)
        if len(self.left) != 1 or is_any_taken:
            return False
        facts = self._facts_of(option=self.left[0])
        readings = self.about[self.left[0].name]
        return (
            bool(facts)
            and all(each.holds is not NOT_KNOWN for each in facts)
            and not any(each.says is Says.AGAINST for each in readings)
        )

    def _facts_of(self, *, option: Option) -> list[Fact]:
        """
        :return: What was looked up in the world of an option.
        """
        return [each for each in self.step.facts if each.option == option.name]

    # %% whoever is listened to

    def _follow_who_is_listened_to(self, *, possible: Sequence[Option]) -> None:
        """
        Leaves only what the first one who likes something likes best.

        One who is only against some options says nothing for the others, so whoever
        comes next is heard about those. If the expert only guesses, what the others say
        is weighed too.

        :param possible: The options that nothing has ruled out.
        """
        for system in self.listened_to:
            own = self._own_readings(system=system)
            liked = [each for each in own if each.says is Says.FOR]
            if not liked:
                self._leave_out_what_does_not_suit(
                    system=system, own=own, possible=possible
                )
                continue
            best = min(each.said.rank for each in liked)
            reasons = [each for each in liked if each.said.rank == best]
            if not all(each.said.is_guess for each in reasons):
                named = {each.about for each in reasons}
                self.preference = Preference(system=system, readings=reasons)
                self.left = [each for each in self.left if each.name in named]
            return

    def _own_readings(self, *, system: str) -> list[Reading]:
        """
        :return: What a system said of the options that are left. Its own word on an
            option comes before what a model made of something general that it said.
        """
        own = [
            reading
            for option in self.left
            for reading in self.about[option.name]
            if reading.expert.name == system
        ]
        judged = {each.about for each in own if each.said.says is not None}
        return [
            each
            for each in own
            if each.said.says is not None or each.about not in judged
        ]

    def _leave_out_what_does_not_suit(
        self, *, system: str, own: Sequence[Reading], possible: Sequence[Option]
    ) -> None:
        """
        Leaves out what a system is against, unless nothing would be left then.
        """
        against = [
            each for each in own if each.says is Says.AGAINST and not each.said.is_guess
        ]
        reasons = [
            each for each in against if each.said.says is Says.AGAINST
        ] or against
        unsuitable = {each.about for each in reasons}
        suitable = [each for each in self.left if each.name not in unsuitable]
        if not reasons or not suitable:
            return
        self.narrowing = self.narrowing or Preference(system=system, readings=reasons)
        self.left = suitable
        for option in possible:
            if option not in self.left and option.name not in self.left_out:
                self.left_out[option.name] = [
                    each for each in reasons if each.about == option.name
                ]

    def _weigh_objections(self, *, possible: Sequence[Option]) -> None:
        """
        Leaves out what is preferred although another system says of it that it does not
        suit, or brings back everything if that is so for all that is preferred.
        """
        if self.preference is None:
            return
        self.contested = self._objections()
        if len(self.contested) == len(self.left):
            self.is_weighed = True
            self.left = [*possible]
            return
        self.left = [each for each in self.left if each.name not in self.contested]
        self.left_out.update(self.contested)

    def _objections(self) -> dict[str, list[Reading]]:
        """
        Finds who says of a preferred option itself that it does not suit.

        It has to be the system's own word and no guess, and does not count if the
        preferring system was right more often in such cases.

        :return: The objections, by the name of the option.
        """
        found = {}
        for option in self.left:
            against = [
                each
                for each in self.about[option.name]
                if self._is_objection(reading=each)
            ]
            if against:
                found[option.name] = against
        return found

    def _is_objection(self, *, reading: Reading) -> bool:
        """
        :return: Whether a reading counts against what is preferred.
        """
        preferring, objecting = self.preference.system, reading.expert.name
        return (
            reading.says is Says.AGAINST
            and reading.said.says is Says.AGAINST
            and not reading.said.is_guess
            and objecting != preferring
            and not self.step.coordinator.trust.leads(
                system=preferring, over=objecting, sort=self.sort_of_question
            )
        )

    def _is_the_preference_clear(self) -> bool:
        """
        :return: Whether exactly one option is left that somebody prefers.
        """
        return (
            self.preference is not None
            and not self.is_weighed
            and len(self.left) == 1
            and any(
                each.about == self.left[0].name for each in self.preference.readings
            )
        )

    def _decide_by_preference(self, *, possible: Sequence[Option]) -> Decision:
        """
        :param possible: The options that nothing has ruled out.
        :return: What whoever is listened to would take.
        """
        followed, usual = self.preference.system, self.usual_expert
        reasons = [
            each for each in self.preference.readings if each.about == self.left[0].name
        ]
        because = f"{followed} says so"
        if followed != usual:
            because += f", and has been right more often than {usual} here"
        because += f": {reasons[0].said.words}"
        if self.narrowing is not None and self.narrowing.system != followed:
            # it is what kept the usual expert from its favourite, so it was followed
            followed, against = self.narrowing.system, self.narrowing.readings
            because = (
                f"{followed} says {against[0].said.words}, and has been right more often "
                f"than {usual} here; of the others, {because}"
            )
            reasons = [*reasons, *against]
        decision = self._decision(
            chosen=self.left[0], settled_by=By.EXPERT, because=because, rests_on=reasons
        )
        self._note_clashes(decision=decision, followed=followed, possible=possible)
        return decision

    def _is_first_choice(self, *, chosen: Option) -> bool:
        """
        :return: Whether whoever is listened to would have liked nothing more, whatever
            the world allows.
        """
        for system in self.listened_to:
            liked = [
                reading
                for readings in self.about.values()
                for reading in readings
                if reading.expert.name == system and reading.says is Says.FOR
            ]
            if liked:
                best = min(each.said.rank for each in liked)
                return any(
                    each.about == chosen.name and each.said.rank == best
                    for each in liked
                )
        return True

    # %% reasoning

    def _decide_by_reasoning(self) -> Decision:
        """
        :return: What follows from what was said and seen of the options that are left.
        """
        named = self._what_can_be_named()
        answer = self.reason(asked=self._still_open(said=named)) if named else None
        preferred = (
            []
            if self.preference is None or self.is_weighed
            else self.preference.readings
        )
        if answer is None:
            return self._decide_without_an_answer(preferred=preferred)
        if answer.missing:
            self.step.missing.append(answer.missing)
        because = answer.because
        if answer.choice == NoSingleOption.ANY:
            chosen = self.left[0]
            names = ", ".join(each.name for each in self.left)
            because = f"{names} are equally good, so it is the first of them: {because}"
        else:
            chosen = next(
                (each for each in self.left if each.name == answer.choice), None
            )
        decision = self._decision(
            chosen=chosen,
            settled_by=By.REASONING,
            because=because,
            rests_on=[*answer.rests_on, *preferred],
            said_by=answer.said_by,
            is_known=answer.is_known,
        )
        if self.is_weighed and chosen is not None:
            self._note_what_was_weighed(decision=decision)
        return decision

    def _what_can_be_named(self) -> dict[str, Statement]:
        """
        :return: By label, the statements and facts that a reason can follow from.
        """
        names = {each.name for each in self.left}
        read = {id(each.said) for each in self.step.readings if each.about in names}
        said = {
            label: each
            for label, each in self.step.said_by_label.items()
            if id(each) in read
        }
        seen = {
            label: each
            for label, each in self.step.facts_by_label.items()
            if each.option in names or each.option is None
        }
        looked_up = {
            label: each.fact
            for label, each in self.step.looked_up_by_label.items()
            if each.fact.option in names or each.fact.option is None
        }
        return said | seen | looked_up

    def _still_open(self, *, said: Mapping[str, Statement]) -> StillOpen:
        """
        :return: What a model is asked about the options that are left.
        """
        is_any_good = all(
            any(each.says is Says.FOR for each in self.about[option.name])
            for option in self.left
        )
        return StillOpen(
            step=self.step,
            field=self.open_field,
            left=self.left,
            said=said,
            is_any_good=is_any_good,
        )

    def _decide_without_an_answer(self, *, preferred: Sequence[Reading]) -> Decision:
        """
        :param preferred: What whoever is listened to said for some of the options.
        :return: The first option if all are preferred alike, and otherwise nothing.
        """
        names = [each.name for each in self.left]
        if preferred and {*names} <= {each.about for each in preferred}:
            return self._decision(
                chosen=self.left[0],
                settled_by=By.EXPERT,
                because=f"{self.preference.system} finds {', '.join(names)} equally good, and "
                f"nobody gave a reason that tells them apart, so it is the first of them",
                rests_on=preferred,
            )
        return self._decision(
            chosen=None,
            settled_by=By.NOBODY,
            because=f"{', '.join(sorted(names))} are left, and nobody could say which to take",
        )

    # %% noting who wanted something else

    def _note_clashes(
        self, *, decision: Decision, followed: str, possible: Sequence[Option]
    ) -> None:
        """
        Keeps who wanted something else that would have been possible too, so that it
        can turn out who was right.
        """
        chosen = decision.chosen.name
        others = [each.name for each in possible if each is not decision.chosen]
        for expert in self.step.experts:
            own = [
                reading
                for name in (chosen, *others)
                for reading in self.about[name]
                if reading.expert is expert
            ]
            agrees = any(each.about == chosen and each.says is Says.FOR for each in own)
            if expert.name == followed or agrees:
                continue
            against = next(
                (
                    each
                    for each in own
                    if each.about == chosen and each.says is Says.AGAINST
                ),
                None,
            )
            instead = min(
                (
                    each
                    for each in own
                    if each.about != chosen and each.says is Says.FOR
                ),
                key=lambda each: each.said.rank,
                default=None,
            )
            if against is None and instead is None:
                continue
            if instead is not None and instead not in decision.overruled:
                decision.overruled.append(instead)
            self.step.coordinator.note_clash(
                step=self.step,
                sort=self.sort_of_question,
                followed=followed,
                other=expert.name,
                chosen=chosen,
                instead=instead.about if instead is not None else None,
                situation=self.step.situation,
                would_show=against.would_show if against is not None else None,
            )

    def _note_what_was_weighed(self, *, decision: Decision) -> None:
        """
        Keeps who wanted what, whichever of them reasoning has followed.
        """
        chosen, preferring = decision.chosen.name, self.preference.system
        is_preferred = chosen in self.contested
        favourite = chosen if is_preferred else next(iter(self.contested))
        for reading in self.contested[favourite]:
            objecting = reading.expert.name
            self.step.coordinator.note_clash(
                step=self.step,
                sort=self.sort_of_question,
                followed=preferring if is_preferred else objecting,
                other=objecting if is_preferred else preferring,
                chosen=chosen,
                instead=None if is_preferred else favourite,
                situation=self.step.situation,
                would_show=reading.would_show if is_preferred else None,
            )


# %% adding a way of doing it


@dataclass(kw_only=True)
class AddingWay(SettlingField):
    """
    Decides whether a way of doing the action is added.

    It is added if what a system says asks for it. If another one is against it, the
    expert counts, and reasoning if that has not said anything.
    """

    open_field: OpenWay
    """
    What is to be added or not.
    """

    def decide(self) -> Decision:
        if self.step.not_understood:
            return self._decision(
                is_added=None,
                settled_by=By.NOBODY,
                because=self.step.unread_because,
                rests_on=self.step.not_understood,
            )
        about = [
            each for each in self.step.readings if each.about == self.open_field.name
        ]
        if not about:
            nothing = self.step.nothing_to_mind.get(self.open_field.name)
            return self._decision(
                is_added=False,
                settled_by=By.USUAL,
                because=nothing or "nobody asked for it",
            )
        wanted = [each for each in about if each.says is Says.FOR]
        unwanted = [each for each in about if each.says is Says.AGAINST]
        if wanted and unwanted:
            by_expert = self._decide_by_expert(wanted=wanted, unwanted=unwanted)
            return by_expert or self._decide_by_reasoning(about=about)
        is_by_expert = any(each.expert.name in self.listened_to for each in about)
        reasons = (
            f"{each.expert.name}: {each.because or each.said.words}" for each in about
        )
        return self._decision(
            is_added=bool(wanted),
            settled_by=By.EXPERT if is_by_expert else By.REASONING,
            because="; ".join(dict.fromkeys(reasons)),
            rests_on=about,
            said_by=next((each.said_by for each in about if each.said_by), None),
        )

    def _decision(
        self,
        *,
        is_added: bool | None,
        settled_by: By,
        because: str,
        rests_on: Sequence[Statement] = (),
        overruled: Sequence[Reading] = (),
        said_by: str | None = None,
        is_known: bool = False,
    ) -> Decision:
        """
        :return: The decision for the way.
        """
        return Decision(
            step=self.step,
            field=self.open_field.name,
            is_added=is_added,
            settled_by=settled_by,
            because=because,
            rests_on=[*rests_on],
            overruled=[*overruled],
            said_by=said_by,
            is_known=is_known,
        )

    def _decide_by_expert(
        self, *, wanted: Sequence[Reading], unwanted: Sequence[Reading]
    ) -> Decision | None:
        """
        :return: What the first one says who is listened to and is on one side only;
            none if there is nobody like that.
        """
        for system in self.listened_to:
            own_wanted = [each for each in wanted if each.expert.name == system]
            own_unwanted = [each for each in unwanted if each.expert.name == system]
            if bool(own_wanted) == bool(own_unwanted):
                continue
            own = own_wanted or own_unwanted
            return self._decision(
                is_added=bool(own_wanted),
                settled_by=By.EXPERT,
                because=f"{system} says so: {own[0].because or own[0].said.words}",
                rests_on=own,
                overruled=unwanted if own_wanted else wanted,
            )
        return None

    def _decide_by_reasoning(self, *, about: Sequence[Reading]) -> Decision:
        """
        :param about: What was read for the way, for it and against it.
        :return: What a model makes of that.
        """
        with_it, without = self.open_field.options
        read = {id(each.said) for each in about}
        said = {
            label: each
            for label, each in self.step.said_by_label.items()
            if id(each) in read
        }
        answer = self.reason(
            asked=StillOpen(
                step=self.step,
                field=self.open_field,
                left=[with_it, without],
                said=said,
            )
        )
        if answer is None or answer.choice not in (with_it.name, without.name):
            return self._decision(
                is_added=None,
                settled_by=By.NOBODY,
                because="what was said is for it and against it, and nobody could say which counts",
                rests_on=about,
            )
        return self._decision(
            is_added=answer.choice == with_it.name,
            settled_by=By.REASONING,
            because=answer.because,
            rests_on=answer.rests_on,
            said_by=answer.said_by,
            is_known=answer.is_known,
        )


# %% finding numbers


@dataclass(kw_only=True)
class FindingNumbers:
    """
    Finds all the numbers of a step at once, since a model is asked for them together.
    """

    step: Step
    """
    The step that the numbers belong to.
    """

    numbers: list[OpenNumber]
    """
    The numbers that are needed, without those of ways that are not added.
    """

    failures: dict[str, list[FailedValue]] = field(default_factory=dict, init=False)
    """
    By the name of the number, what was taken for it and is not to be taken again.
    """

    def decide(self) -> list[Decision]:
        """
        :return: What is decided for each of the numbers.
        """
        if self.step.not_understood:
            return [self._decide_nothing(number=each) for each in self.numbers]
        minded = {each.name: self._minded_for(number=each) for each in self.numbers}
        self.failures = {
            each.name: self.step.failures_that_count(name=each.name)
            for each in self.numbers
        }
        answers = self._known(minded=minded)
        unknown = {
            name: readings
            for name, readings in minded.items()
            if readings and name not in answers and name not in self._already_careful
        }
        answers |= self._asked(minded=unknown) if unknown else {}
        return [
            self._decide_number(
                number=each, minded=minded[each.name], answer=answers.get(each.name)
            )
            for each in self.numbers
        ]

    @property
    def _already_careful(self) -> set[str]:
        """
        The numbers of which the usual one is the most careful one there is, and has not
        failed yet, so that a model could only make them less careful.
        """
        return {
            each.name
            for each in self.numbers
            if each.is_usually_careful and not self.failures[each.name]
        }

    def _minded_for(self, *, number: OpenNumber) -> dict[str, Reading]:
        """
        :return: By the label of the statement, what has to be minded for a number.
        """
        labels = {id(each): label for label, each in self.step.said_by_label.items()}
        return {
            labels[id(each.said)]: each
            for each in self.step.readings
            if each.about == number.name
        }

    def _known(
        self, *, minded: Mapping[str, Mapping[str, Reading]]
    ) -> dict[str, ReasonedNumber]:
        """
        :param minded: By number and label, what has to be minded.
        :return: The numbers that were found in an earlier step for the same statements.
        """
        found = {}
        for name, readings in minded.items():
            if not readings:
                continue
            known = self.step.coordinator.experience.number(
                step=self.step,
                name=name,
                minded=[each.said for each in readings.values()],
            )
            if known is None or self._is_ruled_out(name=name, number=known.number):
                continue
            cannot = [
                label
                for label, each in readings.items()
                if each.said.what_is_kept in known.cannot_keep
            ]
            found[name] = ReasonedNumber(
                number=known.number,
                because=known.because,
                keeps=[label for label in readings if label not in cannot],
                cannot_keep=cannot,
                said_by=known.said_by,
                is_known=True,
            )
        return found

    def _asked(
        self, *, minded: Mapping[str, Mapping[str, Reading]]
    ) -> dict[str, ReasonedNumber]:
        """
        Asks a model several times at once, since it says another number each time, and
        keeps the one in the middle with its own reason. Of the same number, it is the
        answer in the middle by how much cannot be kept, so one answer alone that finds
        nothing safe does not stop the robot.

        :param minded: By number and label, what has to be minded.
        :return: The numbers that the model gave.
        """
        coordinator = self.step.coordinator
        experience = coordinator.experience
        about = Cared(
            step=self.step,
            cares=minded,
            failures={name: self.failures[name] for name in minded},
            failures_elsewhere={
                name: experience.failures_elsewhere(step=self.step, name=name)
                for name in minded
            },
        )
        started = [
            coordinator.start(contract=WhichNumber(), about=about)
            for _ in range(coordinator.times_for_a_number)
        ]
        answers: defaultdict[str, list[ReasonedNumber]] = defaultdict(list)
        for answer in [each.result() for each in started]:
            for data in answer["numbers"] if answer is not None else ():
                number = ReasonedNumber.from_json(
                    data=data, said_by=coordinator.model_name
                )
                answers[data["name"]].append(number)
        found = {}
        for name, numbers in answers.items():
            numbers.sort(key=lambda each: (each.number, len(each.cannot_keep)))
            found[name] = middle = numbers[(len(numbers) - 1) // 2]
            experience.keep_number(
                step=self.step,
                name=name,
                number=middle.number,
                keeps=[minded[name][label].said for label in middle.keeps],
                cannot_keep=[minded[name][label].said for label in middle.cannot_keep],
                because=middle.because,
                model=coordinator.model_name,
            )
        return found

    def _is_ruled_out(self, *, name: str, number: float) -> bool:
        """
        :return: Whether a number is not to be taken since it, or one close to it, did
            not work.
        """
        return any(each.rules_out(number=number) for each in self.failures[name])

    def _decide_after_failures(
        self, *, number: OpenNumber, minded: Mapping[str, Reading], why: str
    ) -> Decision:
        """
        Whatever was a reason for the number that failed still is one, so the new one
        stays as close to it as it can.

        :param minded: By label, what has to be minded for the number.
        :param why: Why nobody has said a number.
        :return: The number that comes next. If there is none left, it stays as usual,
            unless something could be damaged for good.
        """
        failures = self.failures[number.name]
        value = AnotherNumber(number=number, failures=failures).find()
        if value is None:
            decision = self._decide_without_an_answer(number=number, minded=minded)
            decision.because = f"{failures[-1]}, and nothing else is left; {why}"
            decision.rests_on = [*failures, *decision.rests_on]
            return decision
        return Decision(
            step=self.step,
            field=number.name,
            number=value,
            settled_by=By.FAILED_TRY,
            because=f"{failures[-1]}, so now {failures[-1].rather}; {why}",
            rests_on=[*failures, *minded.values()],
        )

    def _decide_nothing(self, *, number: OpenNumber) -> Decision:
        """
        :return: That a number stays open, since something could not be read.
        """
        return Decision(
            step=self.step,
            field=number.name,
            settled_by=By.NOBODY,
            because=self.step.unread_because,
        )

    def _decide_number(
        self,
        *,
        number: OpenNumber,
        minded: Mapping[str, Reading],
        answer: ReasonedNumber | None,
    ) -> Decision:
        """
        :param minded: By label, what has to be minded for the number.
        :param answer: What was found for it, if anything.
        :return: What is decided for the number.
        """
        failures = self.failures[number.name]
        if not minded:
            nothing = self.step.nothing_to_mind.get(number.name)
            if self._is_ruled_out(name=number.name, number=number.usual):
                return self._decide_after_failures(
                    number=number, minded=minded, why="nobody asked for a number"
                )
            return Decision(
                step=self.step,
                field=number.name,
                number=number.usual,
                settled_by=By.USUAL,
                because=nothing or "nobody asked for anything else",
            )
        if answer is None and number.name in self._already_careful:
            return Decision(
                step=self.step,
                field=number.name,
                number=number.usual,
                settled_by=By.USUAL,
                because="the usual number is as careful as can be already",
                rests_on=[*minded.values()],
            )
        if answer is None and failures:
            return self._decide_after_failures(
                number=number, minded=minded, why="nobody could say which one fits"
            )
        if answer is None:
            return self._decide_without_an_answer(number=number, minded=minded)
        keeps = [minded[label] for label in answer.keeps]
        cannot_keep = [minded[label] for label in answer.cannot_keep]
        if any(each.cannot_be_undone for each in cannot_keep):
            # no number keeps to both of two warnings, so the robot holds still
            return Decision(
                step=self.step,
                field=number.name,
                settled_by=By.CARE,
                because=f"no number keeps to all of it: {answer.because}",
                rests_on=[*keeps, *cannot_keep],
                said_by=answer.said_by,
                is_known=answer.is_known,
            )
        return Decision(
            step=self.step,
            field=number.name,
            number=float(answer.number),
            settled_by=By.REASONING,
            because=answer.because,
            rests_on=[*failures, *keeps],
            overruled=cannot_keep,
            said_by=answer.said_by,
            is_known=answer.is_known,
        )

    def _decide_without_an_answer(
        self, *, number: OpenNumber, minded: Mapping[str, Reading]
    ) -> Decision:
        """
        :return: The usual number, or none if something could be damaged for good.
        """
        is_lasting = any(each.cannot_be_undone for each in minded.values())
        because = "nobody could say which number fits"
        if is_lasting:
            because += ", and something could be damaged for good"
        else:
            because += ", so it stays as usual"
        return Decision(
            step=self.step,
            field=number.name,
            number=None if is_lasting else number.usual,
            settled_by=By.NOBODY,
            because=because,
            rests_on=[*minded.values()],
        )
