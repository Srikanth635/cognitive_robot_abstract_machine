"""
Several actions one after the other as one causal model.  A failure can have its cause in an earlier action that seemed to go well (Diehl and Ramirez-Amaro 2023), such as a cup that
was gripped loosely and slips while it is carried.  Each step keeps its own model.  What a model is asked is only which circumstances of a later step an earlier step decides, and how.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import TEXT, Contract, record

from kr_systems.knowledge_systems.causal.checks import MOST_CAUSES, Said, SaidMechanism, SaidVariable, problems_of_links, read
from kr_systems.knowledge_systems.causal.equations import Rule
from kr_systems.knowledge_systems.causal.questions import RULE, RULES, plain, several
from kr_systems.knowledge_systems.causal.words import Role


@dataclass(frozen=True, kw_only=True)
class Step:
    label: str
    """What its variables are called by, such as "carrying"."""
    action: str
    things: typing.Mapping[str, str]
    """What takes part, by its role, in words.  The same words are the same thing."""
    said: Said

    def named(self, name: str) -> str:
        return f"{self.label} {name}"

    @property
    def variables(self) -> list[SaidVariable]:
        return [
            SaidVariable(
                name=self.named(each.name), about=each.about and self.named(each.about), role=each.role, values=each.values, usual=each.usual, wanted=each.wanted
            )
            for each in self.said.variables
        ]  # fmt: skip

    @property
    def mechanisms(self) -> list[SaidMechanism]:
        return [
            SaidMechanism(
                effect=self.named(each.effect),
                how=each.how,
                rules=tuple(Rule(when={self.named(name): some for name, some in rule.when.items()}, then=rule.then) for rule in each.rules),
                otherwise=each.otherwise,
            )
            for each in self.said.mechanisms
        ]


Steps = tuple[Step, ...]


def usual_label(*, action: str) -> str:
    """What a step is called by if the action of this name is done once."""
    return "".join(f" {letter.lower()}" if letter.isupper() else letter for letter in action).strip()


def links_of_steps(*, links: typing.Sequence[typing.Any], steps: Steps) -> list[typing.Any]:
    """Links that were said of the actions, such as "placing object held", in the names of the variables of these steps."""
    labels = {f"{usual_label(action=step.action)} ": f"{step.label} " for step in steps}

    def named(variable: str) -> str:
        return next((new + variable.removeprefix(usual) for usual, new in labels.items() if variable.startswith(usual)), variable)

    return [
        link
        | {
            "effect": named(link["effect"]),
            "rules": [rule | {"when": [one | {"variable": named(one["variable"])} for one in rule["when"]]} for rule in link["rules"]],
        }
        for link in links
    ]


def joined(steps: Steps, links: typing.Sequence[SaidMechanism]) -> Said:
    """One model of everything.  What a link decides is not given any more."""
    linked = {each.effect for each in links}
    variables = [
        SaidVariable(name=each.name, about=each.about, role=Role.FOLLOWS, values=each.values, usual=each.usual, wanted=()) if each.name in linked else each
        for step in steps
        for each in step.variables
    ]
    return Said(
        found=steps[0].said.found,
        participants=tuple(step.named(each) for step in steps for each in step.said.participants),
        variables=tuple(variables),
        mechanisms=(*(each for step in steps for each in step.mechanisms), *links),
    )


class LinksBetweenSteps(Contract[Steps, list[SaidMechanism]]):
    """Which circumstances of a later step earlier steps decide."""

    task = (
        "A household robot carries out several actions one after the other, and has a causal model of each (Pearl 2009). What an earlier action leaves behind can be a circumstance of "
        "a later one. You say where that is so, so that the robot can find the cause of a failure in an earlier step."
    )
    rules = (
        *RULES[:4],
        "Only tie steps together where the later circumstance really is what the earlier step left behind, for the same thing. Most circumstances do not depend on earlier steps.",
        "Write short, plain English.",
    )
    attempts = 3

    def subject(self, about: Steps) -> str:
        return ", then ".join(f"{each.action}({', '.join(f'{role}={thing}' for role, thing in each.things.items())})" for each in about)

    def background(self, about: Steps) -> dict[str, str]:
        def told(step: Step) -> str:
            who = f" ({', '.join(f'{role}: {thing}' for role, thing in step.things.items())})" if step.things else ""
            lines = [f"{step.label}: {step.action}{who}"]
            lines += [f"- {each.name}: {', '.join(each.values)} ({each.role}, usually {each.usual})" for each in step.variables]
            return "\n".join(lines)

        return {"steps": "\n\n".join(map(told, about))}

    def request(self, about: Steps) -> str:
        return f"""For every variable that is "{Role.GIVEN}" in a later step, ask: do variables of earlier steps decide it? Leave out those for which the answer is no. For each other one, give in "links":
- "effect": the variable of the later step, exactly as it is called above.
- "how": what goes on physically, in one sentence.
- "rules": gone through from the first to the last, and the first one whose conditions are all true decides. A condition names a variable of an earlier step and in "is" the values with \
which it is true. At most {MOST_CAUSES} causes for one effect, and only direct ones.
- "otherwise": the value if no rule applies.
With all usual values, the rules have to give the usual value of the effect. If nothing is tied together, "links" is empty."""

    def schema(self, about: Steps) -> dict[str, typing.Any]:
        return record(links=several(record(effect=TEXT, how=TEXT, rules=several(RULE), otherwise=TEXT)))

    def tidied(self, data: typing.Any) -> typing.Any:
        return {
            "links": [
                each
                | {
                    "effect": plain(each["effect"]),
                    "rules": [
                        {"when": [{"variable": plain(one["variable"]), "is": [*map(plain, one["is"])]} for one in rule["when"]], "then": plain(rule["then"])}
                        for rule in each["rules"]
                    ],
                    "otherwise": plain(each["otherwise"]),
                }
                for each in data["links"]
            ]
        }

    def read(self, about: Steps, data: typing.Any) -> list[SaidMechanism]:
        return list(read({"found": "", "participants": [], "variables": [], "mechanisms": data["links"]}).mechanisms)

    def check(self, about: Steps, answer: list[SaidMechanism]) -> list[str]:
        step_of = {each.name: number for number, step in enumerate(about) for each in step.variables}
        given = {each.name for step in about for each in step.variables if each.role is Role.GIVEN}
        problems = []
        for each in answer:
            if each.effect not in given:
                problems.append(f"{each.effect} is no variable that is given in a step.")
                continue
            for cause in dict.fromkeys(name for rule in each.rules for name in rule.when):
                if cause in step_of and step_of[cause] >= step_of[each.effect]:
                    problems.append(f"{cause} is not of a step before {each.effect}.")
        return problems or problems_of_links(joined(about, answer))
