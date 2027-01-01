"""Makes objects of what was said."""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Mapping
from types import MappingProxyType

from kr_systems.knowledge_systems.causal.causal_model import CausalModel, CausalVariable, Mechanism
from kr_systems.knowledge_systems.causal.checks import Said
from kr_systems.knowledge_systems.causal.runs import Runs
from kr_systems.knowledge_systems.causal.scales import Scale


def build(
    name: str, said: Said, things: Mapping[str, typing.Any], said_by: str | None, runs: Runs | None = None, scales: Mapping[str, Scale] = MappingProxyType({})
) -> CausalModel:
    """
    :param things: what the participants are, by the names that the model uses.  One that is left out is its name.
    :param runs: what was observed of it so far.
    :param scales: what the values of some variables mean in numbers.
    """
    participants = {each: things.get(each, each) for each in said.participants}
    equations = said.equations
    model = CausalModel(name=name, participants=participants, equations=equations, said_by=said_by, runs=Runs() if runs is None else runs)
    model.runs = dataclasses.replace(model.runs, complete=model.completed)  # the list itself stays shared with the other models of this action
    variables = {
        each.name: CausalVariable(
            name=each.name,
            role=each.role,
            values=each.values,
            usual=each.usual,
            wanted=each.wanted,
            about=None if each.about is None else participants[each.about],
            scale=scales.get(each.name),
            model=model,
            said_by=said_by,
        )
        for each in said.variables
    }
    model.variables = [variables[each] for each in equations.order]
    mechanisms = {
        each.effect: Mechanism(
            effect=variables[each.effect],
            causes=[variables[cause] for cause in equations.causes_of(each.effect)],
            how=each.how.strip().rstrip("."),
            rules=each.rules,
            otherwise=each.otherwise,
            model=model,
            said_by=said_by,
        )
        for each in said.mechanisms
    }
    model.mechanisms = [mechanisms[each] for each in equations.order if each in mechanisms]
    return model
