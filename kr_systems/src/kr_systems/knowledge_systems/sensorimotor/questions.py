"""
What a model is asked, and the form in which it has to answer.

The knowledge comes from the model: which phases an action has, what each needs, how things move, what the forces do, what will be sensed and what it means if
that does not come.  The papers give the way of looking at an action, so they are in the instructions.  The form is strict, so that every answer can be read into
the same objects and checked, see ``checks.py``.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import TEXT, Contract, one_of, record

from kr_systems.knowledge_systems.sensorimotor.checks import FOUND, HAPPENS, NONE, Described, problems_of, read
from kr_systems.knowledge_systems.sensorimotor.words import Change, Property, Relation, Role, Sense, Way

TASK = (
    "You describe for a household robot what happens when a person does something with one hand, in the way of Flanagan, Bowman and "
    "Johansson (Control strategies in object manipulation tasks, 2006). An action is a chain of phases. Each phase has a subgoal, and it "
    "ends with an event that can be sensed. The brain predicts how that event will feel, look and sound and when it will come. If it does "
    "not come, or comes too early, that tells what was different from what was believed, and what to do about it."
)

RULES = (
    "Think of one ordinary, successful time that the action is done, once, by one hand.",
    "Name only phases that are needed for the action. Leave out what comes before it and what comes after it.",
    "Use only the parts that are given. The hand is one part, with all its fingers.",
    (
        "Most phases end because two parts begin to touch, or stop touching. Every time that two parts begin or stop to touch is the end of a "
        "phase of its own."
    ),
    (
        'A phase ends with "goal state is reached" only if nothing begins or stops to touch at its end, such as a thing that has been raised to '
        'the height at which it is carried.'
    ),
    "Two parts that touch go on touching until an event says that they stop.",
    "A part can only begin to touch something, or stop, while the hand touches it or moves it, or when it falls.",
    (
        "The grip is the force with which the fingers press on what they hold. The load is the force that pulls along the fingers, such as the "
        "weight of a lifted thing. While something is held, the grip follows the load: it rises and falls together with it, so that nothing "
        "slips."
    ),
    "What the subgoal of a phase brings about is what a later phase needs before it can start.",
    "Give no numbers. Write short, plain English.",
)

PARTS = """hand: the hand that does it
object: the thing that the action is about
support: what the object or the tool lies or stands on, at the start or at the end, or none. What a thing is fixed to, such as what a door hangs on, is no \
support, and the thing never leaves it
tool: a separate thing that the hand takes and then touches the object with, or none. A handle, knob or button that is fixed to the object is part of the \
object and no tool
goal: something else that is touched on purpose with the object, or poured into, and that the object is not put down on, or none
contents: what is in the object, only if it runs out of it in this action, or none"""

def several(item: dict[str, typing.Any]) -> dict[str, typing.Any]:
    return {"type": "array", "items": item}


ROLES = tuple(role for role in Role if role is not Role.OTHER_SUPPORT)
PART, PART_OR_NONE, CHANGE = one_of(ROLES), one_of((*ROLES, NONE)), one_of(Change)
CONDITION = record(first=PART, relation=one_of(Relation), second=PART_OR_NONE, state=TEXT)
MEANS = record(means=TEXT, response=TEXT, corrects=one_of((*Property, NONE)))
PROPERTIES = several(one_of(Property))

FORM = record(
    found=one_of(FOUND),
    parts=record(**{role: TEXT for role in ROLES if role is not Role.HAND}),
    touching_at_start=several(record(first=PART, second=PART)),
    phases=several(
        record(
            name=TEXT,
            needs=several(CONDITION),
            motion=record(moves=PART, way=one_of(Way), words=TEXT),
            ends_with=record(happens=one_of(HAPPENS), first=PART, second=PART_OR_NONE),
            subgoal=CONDITION,
            grip=record(during=CHANGE, at_the_end=CHANGE),
            load=record(during=CHANGE, at_the_end=CHANGE),
            signals=several(record(sense=one_of(Sense), what=TEXT)),
            rests_on=PROPERTIES,
            tells=PROPERTIES,
            if_it_does_not_come=MEANS,
            if_it_comes_too_early=MEANS,
        )
    ),
)
"""The JSON schema of an answer."""

STEPS = """Go through these steps:

1. "found": "done with the hand" if a hand touches, holds or moves a thing in this action. "no contact" if nothing is touched or held on purpose, such as \
walking or looking. "too general" if it is many different actions, such as cooking. If it is not "done with the hand", leave everything else empty.
2. "parts": what each part is in this action, in one to three words. Write "none" for a part that is not there.
3. "touching_at_start": every two parts that touch before the action begins, such as the object and what it stands on, or the contents and the object that \
they are in. The hand touches nothing yet, unless the action says that something is already held.
4. "phases": the phases in their order. For each:
   - "name": one word for the movement. Use these names where they fit: Reach ends when the fingers touch a thing. Lift ends when a held thing \
leaves what it stood on. Transport ends when a held thing touches what it is put on. Release ends when the fingers leave it. Tilt ends when the contents \
begin to run, and Straighten, which turns the vessel back, when they stop. Give every phase another name.
   - "needs": what has to be so before this phase can start. Name everything that it needs, both from the phases before it and from before the action. \
Say it with "first", "relation" and "second". For the relation "is", write "none" as "second" and the state in "state", such as open or upright. For all \
other relations leave "state" empty.
   - "motion": which part moves, which way, and the movement in a few words.
   - "ends_with": the event that ends the phase. For "begin to touch" and "stop touching" the first part is the one that moves. For "begins to run into" \
the first is the contents and the second what they run into. For "stops running out of" the first is the contents and the second what they were in; it \
ends the running even if something is left in there. For "goal state is reached" the first is the part that gets there and the second is "none".
   - "subgoal": what is so as soon as that event has come, and was not so before, in the same form as "needs". For "goal state is reached" say in \
"state" exactly what is reached, such as: the object "is" "at the height at which it is carried".
   - "grip" and "load": what each force does during the phase, and what it does at the event that ends it. Write "none" as long as the hand holds and \
touches nothing. The words "reaches the weight" are for the load when a thing leaves what carried it, and "passes to what is touched" for the load when \
something else begins to carry the thing.
   - "signals": how the event is sensed at the very moment when it comes: "touch" for whatever the fingers feel, also through a thing that they hold, "sight" \
only if someone who does it would clearly see that very moment, and "sound" only if that very moment usually makes a sound. Say in a few words what is felt, \
seen or heard.
   - "rests_on": which properties of the things one has to know to predict when and how the event comes. Name only those that matter.
   - "tells": which properties of the things one learns from how the event feels, looks or sounds. It may be empty.
   - "if_it_does_not_come": the most likely reason, what usually helps, and which property was believed wrongly.
   - "if_it_comes_too_early": the same for an event that comes sooner than predicted.

Before you answer, play it through from the start:
- Whatever stops touching did touch before. Whatever begins to touch did not.
- The hand touches a thing before that thing is moved.
- When a thing is lifted or pulled away from what it lay on, they stop touching. That ends a phase of its own.
- Everything that a phase needs is so when it starts, and each phase after the first needs something that an earlier phase brought about.
- At the end, everything that was moved is held by the hand or touches something else.
- If the hand took hold of something, it lets go of it again in a last phase, unless the action is to have or to use the thing afterwards, such as picking \
it up. A handle that was only pulled to open something is let go."""


@dataclass(frozen=True, kw_only=True)
class AskedAction:
    """An action that somebody asks about."""

    name: str
    described_as: str | None = None
    """The same in more words, if its name says too little."""


class PhasesOfAnAction(Contract[AskedAction, Described]):
    """Which phases an action has, and all that belongs to each."""

    task = TASK
    rules = RULES

    def subject(self, about: AskedAction) -> str:
        return about.name

    def background(self, about: AskedAction) -> dict[str, str]:
        return {"action": about.described_as or about.name, "parts": PARTS}

    def request(self, about: AskedAction) -> str:
        return STEPS

    def schema(self, about: AskedAction) -> dict[str, typing.Any]:
        return FORM

    def read(self, about: AskedAction, data: typing.Any) -> Described:
        return read(data)

    def check(self, about: AskedAction, answer: Described) -> list[str]:
        return problems_of(answer) if answer.found == FOUND[0] else []
