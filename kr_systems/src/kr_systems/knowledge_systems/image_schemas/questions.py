"""
What a model is asked, and the form in which it has to answer.

Which image schemas there are is told to the model, from the classes in ``schemas.py``.  Which of them an event has, between whom and in which order, is what it
says.  An answer is played through and checked by the laws, see ``checks.py``.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import TEXT, Contract, one_of, record

from kr_systems.knowledge_systems.image_schemas.checks import FOUND, problems_of, read
from kr_systems.knowledge_systems.image_schemas.playing import NONE, Said
from kr_systems.knowledge_systems.image_schemas.schemas import RELATIONS
from kr_systems.knowledge_systems.image_schemas.words import Kind, Way

TASK = (
    "You describe for a household robot what happens in an everyday event, in terms of image schemas: the few patterns of space, movement and force that people know "
    "from their own body, such as containment, support and source-path-goal (Johnson 1987). An event is a chain of scenes (Hedblom and others, 2019). A new scene "
    "begins whenever an image schema begins to hold between two participants, or ceases to."
)
RULES = (
    "Think of one ordinary, successful time that it happens.",
    "Name only participants that matter for the event: the things that are named, whoever does it, and what they rest on or are in.",
    "Take a thing as a whole. Name a part of it, such as a door or a lid, only if that part moves differently from the rest.",
    "Say what is really so in space. Nothing is meant figuratively.",
    "A relation goes on until a scene says that it ends.",
    "Give no numbers. Write short, plain English.",
)
KINDS = f"""{Kind.HAND}: a hand that does something. It moves by itself
{Kind.LIVING}: a person, an animal or a whole robot that moves by itself. Name a person only if it matters more than the hand
{Kind.THING}: a solid thing that can move, also a door, a lid or a drawer
{Kind.SUBSTANCE}: something that runs, such as milk or flour
{Kind.PLACE}: something that stays where it is in this event, such as a table, the floor, or a fridge"""

STEPS = """Go through these steps:

1. "found": "event with things" if things move or change places. "nothing moves or changes" for a state, a thought or a word that means nothing. "too general" if \
it is many different events, such as cooking. If it is not "event with things", leave everything else empty.
2. "participants": each with a short name in small letters and its kind. If names are given, use exactly those, and add whatever else takes part.
3. "at_start": every image schema that holds before anything happens. Say what each thing rests on or is in. Name only the closest container: milk in a carton in a fridge \
is Containment of the milk in the carton, and of the carton in the fridge. Say of each container that is open whether it has an Opening. A bowl or a mug always has one.
4. "scenes": the scenes in their order. The first one is how everything is at the start, so nothing begins or ends in it, but something may already move. For each scene:
   - "words": what happens in it, in a few words.
   - "ends": the image schemas that held in the scene before and do not any more.
   - "begins": the image schemas that hold from this scene on.
   - "moves": who moves during this scene, from where ("start") and to where or towards what ("goal"). Write "none" for a start or a goal that is not a participant. Name \
only what makes the others move. What it holds, contains or carries goes along without being named. But name also what is pushed. "way" is "over and over" for the same movement \
again and again, such as stirring or wiping, "turning" for something that turns about itself, such as a lid that is unscrewed, and else "along a path".
   For schemas without a second participant write "none" as "second".

Before you answer, play it through from the start:
- Every scene after the first has something that begins or ends.
- Two things only come together or apart if one of them moves in the scene before or in the same scene.
- When a hand has reached a thing and grips it, that is a Link of the thing with the hand. When it lets go, the Link ends.
- When a held thing is lifted, its Support by what is below ends. When it is put down, a new Support begins.
- Pushing, pressing, squeezing, rubbing and cutting are a Compulsion of the thing by what does it. It ends when that is over. Such an event may well end as it began.
- What is cut, broken or peeled off is a PartWhole before, which ends then. From then on say what it rests on or what holds it.
- To pour, the vessel is Tilted, and that ends when it is upright again. A lid or a cloth that lies on something is a Covering as well as a Support, and what is covered has \
no Opening.
- What goes into or out of a container needs an Opening of it at that time. A closed door, lid or cap has to be opened before, and closing it ends the Opening.
- What falls or runs from one thing into another needs Above in that scene: the thing that it comes from is above where it gets to. End Above when that is over.
- Things do not move by themselves. A hand moves them, or something that carries, holds or pushes them, or they fall.
- At the end everything that was moved rests on something, is in something, or is held."""


RECONSIDER = """The event was described earlier, and then somebody looked while it happened. Both are under "said_and_seen_before". A run that does not fit can have two reasons: \
that time something went wrong, or the description is not how the event goes. Decide which it is. Describe the event again as it goes when it succeeds. A run that \
does not end as described went wrong, and says little about how the event goes. A run that ends as described succeeded. If \
nobody could see whether something came about, the run says nothing of it. So if something never held in any of the runs that \
succeeded, the event does not need it, even if people would do it like that: leave it out, and say what may have brought the change about in its place. Keep everything else."""


def several(item: dict[str, typing.Any]) -> dict[str, typing.Any]:
    return {"type": "array", "items": item}


FACTS = several(record(schema=one_of(RELATIONS), first=TEXT, second=TEXT))
FORM = record(
    found=one_of(FOUND),
    participants=several(record(name=TEXT, kind=one_of(Kind))),
    at_start=FACTS,
    scenes=several(record(words=TEXT, ends=FACTS, begins=FACTS, moves=several(record(mover=TEXT, start=TEXT, goal=TEXT, way=one_of(Way))))),
)
"""The JSON schema of an answer."""


@dataclass(frozen=True, kw_only=True)
class AskedEvent:
    """An event that somebody asks about."""

    name: str
    participants: tuple[str, ...] = ()
    """What those who ask call the things that take part."""
    described_as: str | None = None
    """The same in more words, if its name says too little."""
    before: str | None = None
    """What was said of it earlier, and what was seen since."""


class ScenesOfAnEvent(Contract[AskedEvent, Said]):
    """Which scenes an event has, and which image schemas hold in each."""

    task = TASK
    rules = RULES
    attempts = 3
    """One more than usual, since a mistake in one scene shows in all that follow."""

    def subject(self, about: AskedEvent) -> str:
        return about.name

    def background(self, about: AskedEvent) -> dict[str, str]:
        seen = {} if about.before is None else {"said_and_seen_before": about.before}
        return seen | {
            "event": about.described_as or about.name,
            "names_to_use": ", ".join(about.participants),
            "image_schemas": "\n".join(f"{name}: {each.means}" for name, each in RELATIONS.items()),
            "kinds_of_participants": KINDS,
        }

    def request(self, about: AskedEvent) -> str:
        return STEPS if about.before is None else f"{RECONSIDER}\n\n{STEPS}"

    def schema(self, about: AskedEvent) -> dict[str, typing.Any]:
        return FORM

    def tidied(self, data: typing.Any) -> typing.Any:
        """Schemas without a second participant sometimes come with the first one again, and what holds from the start sometimes with the first scene."""

        def tidy(facts: list[dict[str, str]]) -> list[dict[str, str]]:
            return [each if RELATIONS[each["schema"]].has_relatum else each | {"second": NONE} for each in facts]

        scenes = [scene | {"begins": tidy(scene["begins"]), "ends": tidy(scene["ends"])} for scene in data["scenes"]]
        start = tidy(data["at_start"])
        if scenes and not scenes[0]["ends"]:
            start += [each for each in scenes[0]["begins"] if each not in start]
            scenes[0] = scenes[0] | {"begins": []}
        return data | {"at_start": start, "scenes": scenes}

    def read(self, about: AskedEvent, data: typing.Any) -> Said:
        return read(data)

    def check(self, about: AskedEvent, answer: Said) -> list[str]:
        return problems_of(answer, about.participants) if answer.found == FOUND[0] else []
