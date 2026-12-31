"""What cannot be right in an answer, whatever the event is.  It follows from the laws in ``schemas.py``."""

from __future__ import annotations

import typing

from kr_systems import Unreadable

from kr_systems.knowledge_systems.image_schemas.playing import NONE, Fact, Move, Played, Said, SaidScene, causes, nested, played
from kr_systems.knowledge_systems.image_schemas.schemas import HOLDS_UP, RELATIONS, TOGETHER, Contact
from kr_systems.knowledge_systems.image_schemas.words import Kind, Way

FOUND = ("event with things", "nothing moves or changes", "too general")


def read(data: typing.Any) -> Said:
    """:raises Unreadable: if the data does not have the agreed form."""

    def name(word: str) -> str | None:
        return None if word == NONE else word

    def facts(entries: list[dict[str, str]]) -> list[Fact]:
        return [Fact(each["schema"], each["first"], name(each["second"])) for each in entries]

    try:
        return Said(
            found=data["found"],
            participants={each["name"]: Kind(each["kind"]) for each in data["participants"]},
            at_start=facts(data["at_start"]),
            scenes=[
                SaidScene(
                    words=scene["words"],
                    begins=facts(scene["begins"]),
                    ends=facts(scene["ends"]),
                    moves=[Move(each["mover"], name(each["start"]), name(each["goal"]), Way(each.get("way", Way.PATH))) for each in scene["moves"]],
                )
                for scene in data["scenes"]
            ],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise Unreadable(f"The answer cannot be read: {error!r}.") from error


def problems_of(said: Said, wanted: typing.Collection[str] = ()) -> list[str]:
    """:param wanted: participants that somebody named, so that they have to be among those of the answer."""
    problems = [f"The participant {each!r} is missing." for each in wanted if each not in said.participants]
    problems += _names(said)
    if problems:
        return problems  # the rest would only repeat it
    scenes = played(said)
    if len(scenes) < 2:
        return ["An event has at least two scenes."]
    problems += _changes(said)
    problems += _nested_twice(said, scenes)
    problems += _movements(said, scenes)
    problems += _coming_together(said, scenes)
    problems += _in_the_air(scenes)
    problems += _barriers(said, scenes)
    return problems


def _names(said: Said) -> list[str]:
    facts = [*said.at_start, *(each for scene in said.scenes for each in (*scene.begins, *scene.ends))]
    used = [each for fact in facts for each in fact[1:]] + [each for scene in said.scenes for move in scene.moves for each in move[:3]]
    problems = [f"{each!r} is not one of the participants." for each in dict.fromkeys(used) if each is not None and each not in said.participants]
    problems += [f"{each!r} takes part in nothing. Leave it out, or say what it has to do with the others." for each in said.participants if each not in used]
    for fact in dict.fromkeys(facts):
        if RELATIONS[fact.schema].has_relatum is (fact.second is None):
            problems.append(f"{fact} needs {'a second participant' if fact.second is None else 'no second participant, so write none'}.")
        elif fact.first == fact.second:
            problems.append(f"{fact} has the same participant twice.")
    return problems


def _changes(said: Said) -> list[str]:
    problems, facts = [], set(said.at_start)
    for number, scene in enumerate(said.scenes, 1):
        if number == 1 and (scene.begins or scene.ends):
            problems.append('In scene 1 nothing begins or ends. What is so from the start belongs into "at_start".')
        problems += [f"In scene {number} {each} ends, but it was not so before." for each in scene.ends if each not in facts]
        problems += [f"In scene {number} {each} begins, but it was so already." for each in scene.begins if each in facts and each not in scene.ends]
        if number > 1 and not (scene.begins or scene.ends):
            problems.append(f"In scene {number} nothing begins or ends, so it is still the scene before. Join the two.")
        facts = (facts - set(scene.ends)) | set(scene.begins)
    return problems


def _nested_twice(said: Said, scenes: list[Played]) -> list[str]:
    twice = dict.fromkeys(fact for scene in scenes for fact in nested(scene.facts) if fact in scene.facts)
    return [f"{each} follows from what {each.first} is in. Name only the closest container." for each in twice]


def _movements(said: Said, scenes: list[Played]) -> list[str]:
    problems = []
    for number, scene in enumerate(scenes, 1):
        for name, (move, law) in scene.moving.items():
            if said.participants[name] is Kind.PLACE:
                problems.append(f"In scene {number} {name} moves, but a place stays where it is.")
            elif law is None and causes(said, scene, name) is None:
                problems.append(
                    f"In scene {number} nothing moves {name}. If a hand moves it, let the hand hold it with a Link or push it with a Compulsion in that scene, and let the "
                    f"hand move. If it falls, say with Above that it or what it is in is over {move.goal or 'its goal'} in that scene."
                )
    return problems


def _coming_together(said: Said, scenes: list[Played]) -> list[str]:
    problems = []
    for number, (before, now) in enumerate(zip(scenes, scenes[1:], strict=False), 2):
        moved = {*before.moving, *now.moving}
        for fact, begins in [*((each, True) for each in now.said.begins), *((each, False) for each in now.said.ends)]:
            verb = "begins" if begins else "ends"
            pair = {fact.first, fact.second}
            touched = any(each.isa(*TOGETHER) and {each.first, each.second} == pair for each in before.facts)
            stays = any(each.isa(*TOGETHER) and {each.first, each.second} == pair for each in now.facts)
            if fact.isa(*TOGETHER) and not pair & moved and not (touched if begins else stays or fact.schema in ("Link", "Compulsion")):
                problems.append(f"In scene {number} {fact} {verb}, but neither of the two moves in scene {number - 1} or {number}.")
            into_a_substance = said.participants.get(fact.second) is Kind.SUBSTANCE  # a spoon goes into soup anywhere
            # What breaks apart lets out what is in it, and juice or water is pressed out of what has no opening.
            splits = any(each.schema == "Compulsion" and fact.second == each.first for each in now.facts) or any(
                each.schema == "PartWhole" and fact.second in each[1:] for each in now.said.ends
            )
            opened = Fact("Opening", fact.second, None)
            if fact.schema == "Containment" and not splits and not into_a_substance and opened not in before.facts and opened not in now.facts:
                problems.append(f"In scene {number} {fact} {verb}, but {fact.second} has no free opening then. Say with Opening when it is open.")
            if fact.schema == "Opening" and not moved and not (now.said.ends if begins else now.said.begins):
                problems.append(f"In scene {number} {fact} {verb}, but nothing moves.")
    return problems


def _in_the_air(scenes: list[Played]) -> list[str]:
    """What was held up at some time has to be held up later too, or be moving."""
    problems, once = [], set()
    for number, scene in enumerate(scenes, 1):
        held = {name for each in scene.facts if each.isa(*HOLDS_UP) for name in (each[1:] if each.schema == "Link" else (each.first,))}
        for name in sorted(once - held):
            if number == len(scenes) or name not in scene.moving:
                where = "at the end" if number == len(scenes) else f"in scene {number}"
                problems.append(f"Nothing supports, contains or holds {name} {where}.")
        once |= {each.first for each in scene.facts if each.isa(*HOLDS_UP) and not each.isa(Contact)}
        once |= {each.first for each in scene.facts if each.schema == "Support"}
    return [*dict.fromkeys(problems)]


def _barriers(said: Said, scenes: list[Played]) -> list[str]:
    problems = []
    for number, scene in enumerate(scenes, 1):
        for fact in scene.facts if number == 1 else scene.said.begins:
            if fact.schema == "Blockage" and said.participants[fact.first] is Kind.PLACE:
                problems.append(f"{fact}: a place goes nowhere, so nothing blocks it. The second is what stands in the way.")
            if fact.schema in ("Covering", "Opening"):
                covered = fact.second if fact.schema == "Covering" else fact.first
                if Fact("Opening", covered, None) in scene.facts and any(each.schema == "Covering" and each.second == covered for each in scene.facts):
                    problems.append(f"In scene {number} {covered} is covered and has a free Opening as well. End the one when the other begins.")
    return [*dict.fromkeys(problems)]
