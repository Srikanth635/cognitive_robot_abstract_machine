"""
What a model is asked, and the form in which it has to answer.

What a causal model is and how one is used is from the literature, and is told to the model.  Which variables matter for an action, what acts on what and how, is what it says.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import TEXT, Contract, one_of, record
from kr_systems.forms import violations

from kr_systems.knowledge_systems.causal.checks import FOUND, MOST_CAUSES, NONE, Said, problems_of, read
from kr_systems.knowledge_systems.causal.words import Role

TASK = (
    "You describe for a household robot what makes an everyday action or event turn out as it does, as a structural causal model (Pearl 2009): a few variables, and for each one "
    "that depends on others a mechanism that says how. The robot uses it to say what would happen if something were done differently, why something went wrong, and what to change."
)
RULES = (
    "One variable is a cause of another only if this is so: if somebody reached in and changed the first one alone, with everything else held still, the second would change too. "
    "That two things often go together is not enough.",
    "Say what is so for ordinary things in an ordinary household. Leave out what hardly ever matters.",
    "Each mechanism is a law of its own. It holds in the same way if one of its causes was set by hand.",
    "Use words for values and not numbers.",
    "Each variable can be set by itself. No two variables say the same, or a part of the same, in other words, and the values of one exclude each other.",
    "If the same can come about in two different ways, such as by a blow or by heat, both ways are in the rules.",
    "The examples in the instructions only show the form. Take what matters for this very action.",
    "Write short, plain English. Names of variables have small letters and spaces only.",
)
ROLES = f"""{Role.CHOSEN}: whoever acts can set it, right before or while acting, such as how hard to press or where to put something down
{Role.GIVEN}: it is as it is when the action begins, and whoever acts cannot simply choose it, such as how heavy a thing is or how wet the floor is
{Role.FOLLOWS}: other variables decide it, such as how far something slides or whether it breaks"""

STEPS = f"""Go through these steps:

1. "found": "{FOUND[0]}" if it is something that happens and that can turn out in different ways. "{FOUND[1]}" for a state, a thought or a word that means nothing. \
"{FOUND[2]}" if it is many different actions, such as cooking. If it is not "{FOUND[0]}", leave everything else empty.
2. "participants": the things that matter, each with a short name in small letters. If names are given, use exactly those, and add others only if they matter.
3. "variables": between five and twelve. Begin with one to three outcomes: what somebody would look at afterwards to say whether it went well. Then go back from each: what decides it \
directly, and what decides that? Stop at what is chosen or given. When you look for ways in which it can go wrong, think of the thing itself, of what is in it or on it, of what it \
goes to, of what is around, and of the hand or person who does it. Leave out what does not matter here. For each variable:
   - "name": what can be one way or another, such as "press force" or "floor wet".
   - "about": the participant whose it is, or "{NONE}".
   - "role": one of the roles above.
   - "values": two to four short words, in their order from one end to the other, such as slow, medium, fast. The values of a variable leave nothing out.
   - "usual": the value in an ordinary case that goes well. For what follows, it is what the mechanism gives if everything else is usual.
     If the action or event itself says how something is, such as a wet hand, that is its usual value.
   - "wanted": for an outcome, the values that are a success. Leave it empty for all others.
4. "mechanisms": exactly one for each variable that "{Role.FOLLOWS}", and none for the others:
   - "effect": the name of the variable.
   - "how": what goes on physically between the causes and the effect, in one sentence.
   - "rules": they are gone through from the first to the last, and the first one whose conditions are all true decides. A condition names a variable and in "is" the values with which \
it is true. Only direct causes are named, at most {MOST_CAUSES}: if one thing acts by way of another variable, only that other variable is in the rules.
   - "otherwise": the value if no rule applies.

Before you answer, think it through:
- With all usual values, do the rules give the usual value of everything that follows, and is every outcome wanted then?
- For every outcome, is there a case in which it goes wrong?
- For every condition, is there a case in which it alone makes the difference?
- Does every rule decide in some case, or do the rules before it always come first?
- Does every variable act on an outcome in the end? Leave out those that do not.
- Does nothing act on itself by way of others?"""


def several(item: dict[str, typing.Any]) -> dict[str, typing.Any]:
    return {"type": "array", "items": item}


WORDS = several(TEXT)
CONDITION = record(**{"variable": TEXT, "is": WORDS})
RULE = record(when=several(CONDITION), then=TEXT)
FORM = record(
    found=one_of(FOUND),
    participants=WORDS,
    variables=several(record(name=TEXT, about=TEXT, role=one_of(Role), values=WORDS, usual=TEXT, wanted=WORDS)),
    mechanisms=several(record(effect=TEXT, how=TEXT, rules=several(RULE), otherwise=TEXT)),
)
"""The JSON schema of an answer."""


def form_problems(*, data: typing.Any) -> list[str]:
    """
    :param data: an answer that was kept, whatever was to be considered when it was asked for.
    :return: How it departs from the form.
    """
    return violations(FORM | {"properties": FORM["properties"] | {"left_out": WORDS}}, data)


@dataclass(frozen=True, kw_only=True)
class AskedAction:
    """An action or event that somebody asks about."""

    name: str
    participants: tuple[str, ...] = ()
    """What those who ask call the things that take part."""
    described_as: str | None = None
    """The same in more words, if its name says too little."""
    consider: tuple[str, ...] = ()
    """What those who ask can set or see.  It is for the model to say which of it matters."""


class CausesOfAnAction(Contract[AskedAction, Said]):
    """Which variables decide how an action turns out, and by which mechanisms."""

    task = TASK
    rules = RULES
    attempts = 3
    """One more than usual, since everything has to fit together."""

    def subject(self, about: AskedAction) -> str:
        return about.name

    def background(self, about: AskedAction) -> dict[str, str]:
        return {
            "action_or_event": about.described_as or about.name,
            "names_to_use": ", ".join(about.participants),
            "consider_these_variables": f"{'; '.join(about.consider)}\nThe robot can set or see these, or work them out. You can add others."
            if about.consider
            else "",
            "roles_of_variables": ROLES,
        }

    def request(self, about: AskedAction) -> str:
        if not about.consider:
            return STEPS
        return (
            f'{STEPS}\n\nGive in "left_out" those of the variables to consider that make no difference to how it turns out. Every other one of them is in "variables", under exactly '
            "its name."
        )

    def schema(self, about: AskedAction) -> dict[str, typing.Any]:
        if not about.consider:
            return FORM
        return FORM | {"properties": FORM["properties"] | {"left_out": WORDS}, "required": [*FORM["required"], "left_out"]}

    def tidied(self, data: typing.Any) -> typing.Any:
        """All names and values are written in the same way, so that a query can say ``tilt_speed`` for "tilt speed" and ``half_full`` for "half-full"."""

        def rule(each: dict[str, typing.Any]) -> dict[str, typing.Any]:
            return {"when": [{"variable": plain(one["variable"]), "is": [*map(plain, one["is"])]} for one in each["when"]], "then": plain(each["then"])}

        left_out = {"left_out": [*map(plain, data["left_out"])]} if "left_out" in data else {}
        return data | left_out | {
            "variables": [
                each | {"name": plain(each["name"]), "usual": plain(each["usual"])} | {key: [*map(plain, each[key])] for key in ("values", "wanted")}
                for each in data["variables"]
            ],
            "mechanisms": [
                each | {"effect": plain(each["effect"]), "rules": [*map(rule, each["rules"])], "otherwise": plain(each["otherwise"])}
                for each in data["mechanisms"]
            ],
        }

    def read(self, about: AskedAction, data: typing.Any) -> Said:
        return read(data)

    def check(self, about: AskedAction, answer: Said) -> list[str]:
        if answer.found != FOUND[0]:
            return []
        names = {each.name for each in answer.variables}
        unclear = [each for each in map(plain, about.consider) if (each in names) == (each in answer.left_out)]
        return [f"{each} has to be either a variable under exactly this name, or left out." for each in unclear] or problems_of(answer, about.participants)


def plain(word: str) -> str:
    return " ".join(word.lower().replace("_", " ").replace("-", " ").split())
