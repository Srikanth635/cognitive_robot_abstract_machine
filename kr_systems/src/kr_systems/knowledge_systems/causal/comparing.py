"""Holds what was observed against the mechanisms of a causal model, each by itself."""

from __future__ import annotations

from kr_systems.knowledge_systems.causal.causal_model import CausalModel, Mechanism
from kr_systems.knowledge_systems.causal.runs import Run, evidence_on


def compare(model: CausalModel, *, source: str, noticed: str = "", **observed: str) -> list[Mechanism]:
    """
    Keeps what was observed one time.  It counts as evidence for or against every mechanism that it says something about.  That needs the value of the effect, and of so many of its
    direct causes that the others make no difference.  One time can only show that a mechanism is wrong.  That it agrees may be chance.

    :param source: who observed it, such as a robot, a simulation or a person.
    :param noticed: more about it in words, for whoever revises the model.
    :return: the mechanisms that did not give what was observed.  :meth:`CausalSystem.revise` has a model put them right.
    """
    run = Run(observed=model.values_from(observed), source=source, noticed=noticed)
    model.runs.add(run)
    return [each for each in model.mechanisms if any(not one.agrees for one in evidence_on(model.equations, each.effect.name, [run]))]
