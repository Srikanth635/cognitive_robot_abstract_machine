"""
Reads the answer of a model and says what in it cannot be right.

Nothing here knows any action.  An answer is played through from its first phase to its last, with what touches what.  Whether it is true is another matter:
what passes is a hypothesis, and only observations can say more.
"""

from __future__ import annotations

import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from kr_systems import NoAnswer

from kr_systems.knowledge_systems.sensorimotor.words import Change, Property, Relation, Role, Sense, Way

FOUND = ("done with the hand", "no contact", "too general")
"""What an action can turn out to be.  Only the first has phases."""

NONE = "none"
BEGINS, STOPS, RUNS_INTO, RUNS_NO_MORE, REACHED = "begin to touch", "stop touching", "begins to run into", "stops running out of", "goal state is reached"
HAPPENS = (BEGINS, STOPS, RUNS_INTO, RUNS_NO_MORE, REACHED)
"""How a phase can end."""

MOST_PHASES = 12
HAND, CONTENTS = Role.HAND, Role.CONTENTS
Pair = frozenset[Role]


@dataclass(frozen=True, kw_only=True)
class SaidCondition:
    first: Role
    relation: Relation
    second: Role | None
    words: str

    @property
    def pair(self) -> Pair:
        return frozenset((self.first, self.second)) if self.second is not None else frozenset((self.first,))

    def same_as(self, other: SaidCondition) -> bool:
        plain = [(each.first, each.relation, each.second, each.words.lower().strip(" .")) for each in (self, other)]
        return plain[0] == plain[1]

    def __str__(self) -> str:
        return f"{self.first} {self.relation} {self.words if self.relation is Relation.IS else self.second}"


@dataclass(frozen=True, kw_only=True)
class SaidMeaning:
    means: str
    response: str
    corrects: Property | None


@dataclass(frozen=True, kw_only=True)
class SaidPhase:
    """One phase as a model said it."""

    name: str
    needs: tuple[SaidCondition, ...]
    moves: Role
    way: Way
    movement: str
    happens: str
    first: Role
    second: Role | None
    subgoal: SaidCondition
    grip: tuple[Change, Change]
    """During it, and at the event that ends it."""
    load: tuple[Change, Change]
    signals: tuple[tuple[Sense, str], ...]
    rests_on: tuple[Property, ...]
    tells: tuple[Property, ...]
    if_missing: SaidMeaning
    if_too_early: SaidMeaning

    @property
    def pair(self) -> Pair:
        return frozenset((self.first, self.second)) if self.second is not None else frozenset((self.first,))


class Contacts:
    """What touches what while an answer is played through."""

    def __init__(self, at_start: Iterable[Pair]):
        self.pairs = set(at_start)

    @property
    def in_hand(self) -> frozenset[Role]:
        """What the hand touches."""
        return frozenset(role for pair in self.pairs if HAND in pair for role in pair - {HAND})

    def feels(self, phase: SaidPhase) -> bool:
        """A contact is felt if the hand has a part in it, or something that the hand holds, or what is in that.  A goal state can be if it holds anything."""
        if phase.happens == REACHED:
            return bool(self.in_hand)
        carried = {CONTENTS} if any(CONTENTS in pair and pair & self.in_hand for pair in self.pairs) else set()
        return bool(phase.pair & (self.in_hand | carried | {HAND}))

    def say(self, condition: SaidCondition) -> bool | None:
        """Whether a condition is so, or None if contacts cannot tell."""
        if condition.relation in (Relation.HOLDS, Relation.TOUCHES, Relation.RESTS_ON):
            return condition.pair in self.pairs
        if condition.relation is Relation.IS_FREE_OF:
            if CONTENTS in condition.pair:  # it can have stopped running and still be in there
                return None
            return condition.pair not in self.pairs
        if condition.relation is Relation.IS_IN and CONTENTS in condition.pair:
            return condition.pair in self.pairs
        return None

    def after(self, phase: SaidPhase) -> None:
        if phase.happens in (BEGINS, RUNS_INTO):
            self.pairs.add(phase.pair)
        elif phase.happens == STOPS:
            self.pairs.discard(phase.pair)
        # what stops running can still be in there


@dataclass(kw_only=True)
class Described:
    """An answer that was read."""

    found: str
    names: dict[Role, str]
    """What plays each part, in the words of the model."""
    at_start: list[Pair]
    phases: list[SaidPhase]

    def put_on(self, role: Role) -> Described:
        """The same with something else in the place of the support."""

        def played(each: Role | None) -> Role | None:
            return role if each is Role.SUPPORT else each

        def condition(each: SaidCondition) -> SaidCondition:
            return replace(each, first=played(each.first), second=played(each.second))

        phases = [
            replace(
                each, needs=tuple(map(condition, each.needs)), subgoal=condition(each.subgoal), moves=played(each.moves), first=played(each.first), second=played(each.second)
            )
            for each in self.phases
        ]
        return replace(
            self, names={played(each): words for each, words in self.names.items()}, at_start=[frozenset(map(played, pair)) for pair in self.at_start], phases=phases
        )


def read(answer: typing.Any) -> Described:
    """:raises NoAnswer: if the answer does not have the agreed form."""
    try:
        found = answer["found"]
        if found not in FOUND:
            raise ValueError(found)
        names = {Role(part): words.strip() for part, words in answer["parts"].items()}
        at_start = [frozenset((Role(each["first"]), Role(each["second"]))) for each in answer["touching_at_start"]]
        phases = [_phase(each) for each in answer["phases"]]
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise NoAnswer(f"The answer does not have the agreed form: {error!r}.") from error
    names = {role: words for role, words in names.items() if words and words.lower() != NONE}
    return Described(found=found, names=names, at_start=at_start, phases=phases)


def _phase(said: Mapping[str, typing.Any]) -> SaidPhase:
    end = said["ends_with"]
    if end["happens"] not in HAPPENS:
        raise ValueError(end["happens"])
    return SaidPhase(
        name=said["name"].strip().capitalize(),
        needs=tuple(_condition(each) for each in said["needs"]),
        moves=Role(said["motion"]["moves"]),
        way=Way(said["motion"]["way"]),
        movement=_in_a_sentence(said["motion"]["words"]),
        happens=end["happens"],
        first=Role(end["first"]),
        second=_role(end["second"]) if end["happens"] != REACHED else None,
        subgoal=_condition(said["subgoal"]),
        grip=(Change(said["grip"]["during"]), Change(said["grip"]["at_the_end"])),
        load=(Change(said["load"]["during"]), Change(said["load"]["at_the_end"])),
        signals=tuple((Sense(each["sense"]), _in_a_sentence(each["what"])) for each in said["signals"]),
        rests_on=tuple(dict.fromkeys(Property(each) for each in said["rests_on"])),
        tells=tuple(dict.fromkeys(Property(each) for each in said["tells"])),
        if_missing=_meaning(said["if_it_does_not_come"]),
        if_too_early=_meaning(said["if_it_comes_too_early"]),
    )


def _role(said: str) -> Role | None:
    return None if said == NONE else Role(said)


def _condition(said: Mapping[str, typing.Any]) -> SaidCondition:
    relation = Relation(said["relation"])
    alone = relation is Relation.IS
    return SaidCondition(
        first=Role(said["first"]),
        relation=relation,
        second=None if alone else _role(said["second"]),
        words=said["state"].strip().rstrip(".") if alone else "",
    )


def _meaning(said: Mapping[str, typing.Any]) -> SaidMeaning:
    corrects = None if said["corrects"] == NONE else Property(said["corrects"])
    return SaidMeaning(means=_in_a_sentence(said["means"]), response=_in_a_sentence(said["response"]), corrects=corrects)


def _in_a_sentence(words: str) -> str:
    """Without a capital letter at the beginning and a full stop at the end, so that it can go on after other words."""
    words = words.strip().rstrip(".")
    return words[:1].lower() + words[1:]


def problems_of(said: Described) -> list[str]:
    """Plays the phases through."""
    problems = []
    if Role.OBJECT not in said.names:
        problems.append("There has to be an object.")
    if not 1 <= len(said.phases) <= MOST_PHASES:
        problems.append(f"There have to be between 1 and {MOST_PHASES} phases.")
    if any(len(pair) != 2 for pair in said.at_start):
        return [*problems, "A part cannot touch itself."]
    contacts, moved, results = Contacts(said.at_start), set[Role](), list[SaidCondition]()
    used, names = set().union(*said.at_start), [each.name for each in said.phases]
    problems += [f"Two phases have the name {name}. Give each its own name." for name in dict.fromkeys(names) if names.count(name) > 1]
    for number, phase in enumerate(said.phases, 1):
        about = f"Phase {number} ({phase.name or 'without a name'})"
        used |= phase.pair | {phase.moves} | phase.subgoal.pair | set().union(*(each.pair for each in phase.needs))
        wrong = [*_words_missing(phase), *_needs(phase, contacts, results, number), *_ending(phase, contacts, moved), *_forces(phase, contacts)]
        # touching is not yet holding, so a phase may close the fingers firmly after another one that brought them there
        was_so = contacts.say(phase.subgoal) and phase.subgoal.relation is not Relation.HOLDS
        wrong += _signals(phase, contacts)
        if phase.happens == STOPS:
            moved |= (phase.pair & contacts.in_hand) - {Role.SUPPORT, Role.GOAL}
        contacts.after(phase)
        if contacts.say(phase.subgoal) is False:
            wrong.append(f'the subgoal "{phase.subgoal}" is not so after the event that ends it.')
        elif phase.happens != RUNS_NO_MORE and (was_so or any(phase.subgoal.same_as(each) for each in results[-1:])):
            wrong.append(f'the subgoal "{phase.subgoal}" was already so before it.')
        results.append(phase.subgoal)
        problems += [f"{about}: {each}" for each in wrong]
    problems += [f"The {role} is in a phase, but there is none among the parts." for role in Role if role in used - set(said.names) - {HAND}]
    stood_or_was_held = set().union(*said.at_start)  # what touched nothing from the start is fixed to something that is no part, such as a door
    problems += [
        f"At the end the {role} touches nothing, so it would hang in the air."
        for role in Role
        if role in moved & stood_or_was_held and not any(role in pair for pair in contacts.pairs if CONTENTS not in pair)
    ]
    touched = {*said.at_start, *(phase.pair for phase in said.phases)}
    if Role.TOOL in used and frozenset((Role.TOOL, Role.OBJECT)) not in touched:
        problems.append("The tool never touches the object. If it is a part of the object, it is no tool.")
    if not problems and not any(HAND in pair for pair in touched if len(pair) == 2):
        problems.append("The hand never touches anything.")
    return problems


def _words_missing(phase: SaidPhase) -> list[str]:
    said = {
        "a name": phase.name, "the movement in words": phase.movement, "a reason why its event could be missing": phase.if_missing.means,
        "what helps if its event is missing": phase.if_missing.response, "a reason why its event could come too early": phase.if_too_early.means,
        "what helps if its event comes too early": phase.if_too_early.response,
    }  # fmt: skip
    wrong = [f"it lacks {what}." for what, words in said.items() if not words]
    for each in (*phase.needs, phase.subgoal):
        if each.relation is Relation.IS and not each.words:
            wrong.append(f"the {each.first} is said to be in some state, but not in which.")
        if each.relation is not Relation.IS and (each.second is None or each.first is each.second):
            wrong.append(f'"{each.first} {each.relation}" needs a second part that is another one.')
    return wrong


def _needs(phase: SaidPhase, contacts: Contacts, results: list[SaidCondition], number: int) -> list[str]:
    wrong = [f'it needs "{each}", which is not so when it starts.' for each in phase.needs if contacts.say(each) is False]
    if not phase.needs:
        wrong.append("it does not say what it needs before it can start.")
    elif number > 1 and not any(is_result(need, results) for need in phase.needs):
        wrong.append("it needs nothing that an earlier phase brought about, so the chain is broken.")
    return wrong


def is_result(need: SaidCondition, results: list[SaidCondition]) -> bool:
    """Whether an earlier subgoal is what a phase needs, or says the same of the same two things."""
    return any(need.same_as(each) or (each.second is not None and need.pair == each.pair) for each in results)


def _ending(phase: SaidPhase, contacts: Contacts, moved: set[Role]) -> list[str]:
    if phase.happens == REACHED:
        return []
    if len(phase.pair) != 2:
        return ["the event that ends it needs two different parts."]
    running = CONTENTS in phase.pair
    if running is not (phase.happens in (RUNS_INTO, RUNS_NO_MORE)) or (running and phase.first is not CONTENTS):
        return [f'"{phase.happens}" does not fit {phase.first} and {phase.second}. Contents run, and all other parts touch.']
    wrong = []
    if phase.happens in (BEGINS, RUNS_INTO) and phase.pair in contacts.pairs:
        wrong.append(f"{phase.first} and {phase.second} already touch.")
    if phase.happens in (STOPS, RUNS_NO_MORE) and phase.pair not in contacts.pairs:
        wrong.append(f"{phase.first} and {phase.second} do not touch, so they cannot stop touching.")
    falling = {role for role in phase.pair if not any(role in pair for pair in contacts.pairs)} & moved
    if not running and not phase.pair & (contacts.in_hand | {HAND} | falling):
        wrong.append("the hand touches neither of the two parts of its event, so nothing moves them.")
    return wrong


def _forces(phase: SaidPhase, contacts: Contacts) -> list[str]:
    """What the papers say of forces: none without a contact, and the grip follows the load."""
    (grip, grip_after), (load, load_after) = phase.grip, phase.load
    wrong = []
    if not contacts.in_hand:
        if (grip, load) != (Change.NONE, Change.NONE):
            wrong.append('the hand holds and touches nothing during it, so grip and load are "none" during it.')
        if HAND not in phase.pair and (grip_after, load_after) != (Change.NONE, Change.NONE):
            wrong.append('the hand holds and touches nothing at its end, so grip and load are "none" there.')
        return wrong
    if load in (Change.RISES, Change.FALLS) and grip in (Change.STAYS, Change.NONE):
        wrong.append(f'the load {load} during it, so the grip "follows the load".')
    if phase.happens == STOPS and HAND in phase.pair and len(contacts.in_hand) == 1 and grip_after not in (Change.ENDS, Change.NONE):
        wrong.append('the hand lets go at its end, so the grip "ends" there.')
    if phase.happens == STOPS and Role.SUPPORT in phase.pair and HAND not in phase.pair and load_after is not Change.REACHES_WEIGHT:
        wrong.append('the thing leaves what carried it at its end, so there the load "reaches the weight".')
    return wrong


def _signals(phase: SaidPhase, contacts: Contacts) -> list[str]:
    senses = [sense for sense, _ in phase.signals]
    wrong = [] if senses else ["it does not say how the event that ends it is sensed."]
    if any(not what for _, what in phase.signals):
        wrong.append("a signal lacks what is felt, seen or heard.")
    if len(set(senses)) != len(senses):
        wrong.append("name every sense only once.")
    if Sense.TOUCH in senses and not contacts.feels(phase):
        wrong.append("the hand holds nothing that has a part in its event, so the event cannot be felt by touch.")
    if Sense.TOUCH not in senses and phase.happens in (BEGINS, STOPS) and contacts.feels(phase):
        wrong.append("the hand holds or touches one of the two parts of its event, so the event is felt by touch.")
    return wrong
