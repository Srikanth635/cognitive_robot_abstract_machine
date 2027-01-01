"""Holds what was observed against the mechanisms of a causal model, each by itself."""

from __future__ import annotations

from kr_systems.knowledge_systems.causal.causal_model import CausalModel, Mechanism
from kr_systems.knowledge_systems.causal.runs import Run, evidence_on
from kr_systems.knowledge_systems.causal.words import CausalError


def compare(model: CausalModel, *, source: str, noticed: str = "", is_simulation: bool = True, **observed: str) -> list[Mechanism]:
    """
    Keeps what was observed one time.  It counts as evidence for or against every mechanism that it says something about.  That needs the value of the effect, and of so many of its
    direct causes that the others make no difference.  What :attr:`CausalModel.readings` say is kept with it.  One time can only show that a mechanism is wrong.  That it agrees may be chance.

    :param source: who observed it, such as a robot, a simulation or a person.
    :param is_simulation: whether nothing real was looked at.  Whoever saw a real robot or a person do it has to say so.
    :param noticed: more about it in words, for whoever revises the model.
    :return: the mechanisms that did not give what was observed.  :meth:`CausalSystem.revise` has a model put them right.
    """
    if not observed:
        raise CausalError("Nothing was observed, so there is nothing to keep.")
    run = Run(observed=model.values_from(observed), source=source, noticed=noticed, is_simulation=is_simulation)
    run = model.runs.add(run)
    return [each for each in model.mechanisms if any(not one.agrees for one in evidence_on(model.equations, each.effect.name, [run]))]
