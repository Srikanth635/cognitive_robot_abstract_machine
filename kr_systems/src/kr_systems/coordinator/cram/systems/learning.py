"""
What the systems need besides to learn from a run of Coraplex: seeing which scenes come,
and knowing what can be looked up afterwards means in the words of the causes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.cram_interface.actions import Action
from kr_systems.cram_interface.statecharts import (
    LifeCycleValue,
    TickingExecutorExtension,
)
from kr_systems.knowledge_systems.image_schemas import Following, ImageSchemas, ImageSchemaError
from kr_systems.knowledge_systems.image_schemas.actions import action_called
from kr_systems.knowledge_systems.image_schemas.digital_twin.watching import SceneWatcher
from kr_systems import TEXT, Contract, list_of, one_of, record
from typing_extensions import TYPE_CHECKING, Any, Mapping, Self

from kr_systems.coordinator import Result, Structure
from kr_systems.coordinator.words import Requirement
from kr_systems.coordinator.cram.action.describing import body_behind
from kr_systems.coordinator.cram.systems.structures import ShownVariable, VariableIs

if TYPE_CHECKING:
    from kr_systems.coordinator.cram.action.one_action import OneAction


# %% seeing which scenes come


@dataclass(kw_only=True)
class SceneFollower(TickingExecutorExtension):
    """
    Follows the scenes of one action of a plan, from when it begins until it is over.

    What takes part is only known then, such as which mug it is, so the scenes are
    imagined anew with the things themselves.
    """

    system: ImageSchemas
    """
    The system that imagines the scenes.
    """

    one: OneAction
    """
    The action.
    """

    watcher: SceneWatcher | None = field(default=None, init=False)
    """
    Whoever looks at the world, once the action has begun.
    """

    _is_over: bool = field(default=False, init=False)
    """
    Whether the action has ended.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that nothing gets lost in a copy.
        """
        return self

    @property
    def following(self) -> Following | None:
        """
        What was seen of the scenes so far.
        """
        return None if self.watcher is None else self.watcher.following

    def after_tick(self, *, executor: Any) -> None:
        """
        Looks at the world as long as the action goes on.
        """
        node = self.one.follower.node
        if node is None or self._is_over:
            return
        if self.watcher is None:
            try:
                event = self.system.imagine(self.one.action, **self._things(node=node))
            except ImageSchemaError:  # nobody has described it, so nothing is learned
                self._is_over = True
                return
            self.watcher = SceneWatcher(event=event)
        self.watcher.after_tick(executor=executor)
        if node.life_cycle_state is not LifeCycleValue.RUNNING:
            self._is_over = True
            self.watcher.finish(executor)

    def _things(self, *, node: Action) -> Mapping[str, Any]:
        """
        The others stay words, and nothing is said of them.

        :return: The roles that somebody can be named for.
        """
        hand = self.one.arm.end_effector
        found = {"hand": hand, "object": self.one.thing.root}
        if self.one.open is not None and self.one.places is None:
            found["goal"] = body_behind(vars(node)[self.one.open])
        known = action_called(self.one.action)
        if known is None:
            return found
        return {role: each for role, each in found.items() if role in known.roles}


# %% what a result means for the causes


@dataclass(frozen=True, kw_only=True)
class Shown(Structure):
    """
    What can be looked up after an action, and the variables that it can say something
    about.
    """

    action: str
    """
    The name of the action.
    """

    outcomes: tuple[VariableIs, ...]
    """
    The variables that say how it turned out, each with its values.
    """

    looked_up: tuple[Result, ...]
    """
    What can be looked up afterwards.
    """

    source: str
    """
    Who looks, such as a simulation without forces.
    """

    shows: tuple[str, ...]
    """
    The only sorts of things that it can show.
    """


def result_words(result: Result) -> str:
    """
    :return: A result in words, with roles in the place of the things.
    """
    words = ["the", result.first.replace("_", " "), result.relation]
    if result.second:
        words.append(f"the {result.second.replace('_', ' ')}")
    return " ".join(filter(None, words))


class WhatItShows(Contract[Shown, dict[str, Any]]):
    """
    What can be looked up in the world after an action says about the variables of its
    causal model.
    """

    task = (
        "A household robot has a causal model of an action. Afterwards it looks up a "
        "few things in the world. You say what each result means in terms of the "
        "variables of that model."
    )
    rules = (
        "For each thing that can be looked up, think of both results, "
        f"{Requirement.SO} and {Requirement.NOT_SO}. Give a variable and a value only if "
        "the result alone shows it, whatever else was the case.",
        "If a result leaves it open which value a variable had, leave it out. Do not "
        "guess.",
        "Whoever looks can show only what is listed for it. A variable that is about "
        "anything else, such as how firm, how hard or how fast something was, is not "
        "shown by any result.",
        "Only the variables that are given can be used, with exactly the values that "
        "are given for them.",
    )

    def subject(self, about: Shown) -> str:
        return f"what results show for {about.action}"

    def background(self, about: Shown) -> dict[str, str]:
        """
        :return: By heading, what the model needs to know for the answer.
        """
        variables = [
            f"- {each.variable}: {', '.join(each.values)}" for each in about.outcomes
        ]
        looked_up = [f"- {result_words(each)}" for each in about.looked_up]
        shown = ", ".join(about.shows)
        return {
            "action": about.action,
            "variables": "\n".join(variables),
            "what_is_looked_up": "\n".join(looked_up),
            "who_looks": f"{about.source}, which can show only this: {shown}",
        }

    def request(self, about: Shown) -> str:
        return "Say which result shows which value of which variable."

    def schema(self, about: Shown) -> dict[str, Any]:
        whether_so = {"is": one_of((Requirement.SO, Requirement.NOT_SO))}
        return record(
            shows=list_of(
                what=one_of(map(result_words, about.looked_up)),
                **whether_so,
                variable=one_of(each.variable for each in about.outcomes),
                value=TEXT,
                because=TEXT,
            )
        )

    def read(self, about: Shown, data: Any) -> dict[str, Any]:
        return data

    def check(self, about: Shown, answer: dict[str, Any]) -> list[str]:
        """
        :return: What is wrong with an answer, in sentences for the model.
        """
        values = {each.variable: each.values for each in about.outcomes}
        return [
            f"{each['variable']} cannot be {each['value']!r}, "
            f"only {', '.join(values[each['variable']])}."
            for each in answer["shows"]
            if each["value"] not in values[each["variable"]]
        ]


@dataclass(frozen=True, kw_only=True)
class ShownVariableReader:
    """
    Makes objects of an answer to :class:`WhatItShows`, which are what is kept.
    """

    about: Shown
    """
    What was asked.
    """

    def __call__(self, data: Mapping[str, Any]) -> tuple[ShownVariable, ...]:
        """
        :param data: The answer of a model.
        :return: What each result says about a variable.
        """
        results = {result_words(each): each for each in self.about.looked_up}
        return tuple(
            ShownVariable(
                result=results[each["what"]],
                is_so=each["is"] == Requirement.SO,
                variable=each["variable"],
                value=each["value"],
            )
            for each in data["shows"]
        )
