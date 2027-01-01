"""
Makes of a causal model what CRAM's causal queries need: a class with a field for each variable, and a causal circuit over them.  The query is then CRAM's own, and so is the way in
which it is worked out::

    Pouring = class_for(pouring)
    tried = a(Pouring)(tilt_speed=cause)
    tried.causes_effect(tried.contents_spilled == "yes")
    backend_for(pouring).rank_causes(expression=tried)

A causal model of this system says what follows from what, and not how often anything is the case.  A circuit needs that too.  Unless somebody says how often, every value of what is
decided outside of the model counts the same, so a probability is the share of all cases in which something is so.  It is not how often it happens in a household.
"""

from __future__ import annotations

import enum
import functools
import math
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, make_dataclass

from kr_systems.knowledge_systems.causal import CausalError, CausalModel

if typing.TYPE_CHECKING:
    from krrood.parametrization.probabilistic_backend import ProbabilisticBackend

Weights = Mapping[str, Mapping[str, float]]
"""How often the values of a variable are the case, by its name."""
MOST_CASES = 3_000


def class_for(model: CausalModel) -> type:
    """A dataclass with a field for each variable, and an enumeration of its values as the type of each.  The same model always gives the same class."""
    return _made(model)


@functools.lru_cache(maxsize=64)
def _made(model: CausalModel) -> type:
    fields = []
    for each in model.variables:
        words = {_field(value): value for value in each.values}
        fields.append((_field(each.name), enum.StrEnum("".join(part.title() for part in each.name.split()), words, module=__name__)))
    name = "".join(part.title() if part.islower() else part for part in model.name.split())
    return dataclass(kw_only=True)(make_dataclass(name, fields, kw_only=True, module=__name__))


def _field(name: str) -> str:
    return name.replace(" ", "_")


def backend_for(model: CausalModel, how_often: Weights | None = None, outcomes: Sequence[str] = ()) -> ProbabilisticBackend:
    """
    Answers CRAM's causal queries about :func:`class_for` of this model.

    :param how_often: how often what is decided outside of the model has which value, for those of which somebody knows.
    :param outcomes: what the queries are about.  What does not act on any of these is left out then, which makes no difference to them and is much faster.  Empty for everything.
    :raises CausalError: if there are too many cases to list.
    """
    from krrood.parametrization.model_registries import CausalCircuitRegistry
    from krrood.parametrization.probabilistic_backend import ProbabilisticBackend

    return ProbabilisticBackend(model_registry=CausalCircuitRegistry(circuits={class_for(model): _circuit(model, how_often or {}, outcomes)}))


def _circuit(model: CausalModel, how_often: Weights, outcomes: Sequence[str]) -> typing.Any:
    """
    :param outcomes: as for :func:`backend_for`.
    :return: The causal circuit of CRAM, with a part for each case.
    """
    from krrood.probabilistic_models.distributions.distributions import SymbolicDistribution
    from krrood.probabilistic_models.probabilistic_circuit.causal.causal_circuit import (
        CausalCircuit,
        MarginalDeterminismTreeNode,
    )
    from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
        ProbabilisticCircuit,
        ProductUnit,
        SumUnit,
        leaf,
    )
    from krrood.random_events.set import Set
    from krrood.random_events.variable import Symbolic

    made, equations = class_for(model), model.equations
    asked = [model.variable(each).name for each in outcomes] or equations.order
    counted = {*asked}.union(*map(equations.ancestors, asked))
    order, roots = ([each for each in names if each in counted] for names in (equations.order, equations.roots))
    if (cases := math.prod(len(equations.values[each]) for each in roots)) > MOST_CASES:
        raise CausalError(f"{model.name!r} has {cases} different cases, and at most {MOST_CASES} can be listed. Say with `outcomes` what is asked about.")
    weights = {model.variable(name).name: _shares(model, name, some) for name, some in how_often.items()}
    kinds = {name: made.__dataclass_fields__[_field(name)].type for name in order}
    variables = {name: Symbolic(name=f"{made.__name__}.{_field(name)}", domain=Set.from_iterable(iterable=kind)) for name, kind in kinds.items()}
    circuit = ProbabilisticCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for context in equations.settings(roots):
        share = math.prod(weights[name][value] if name in weights else 1 / len(equations.values[name]) for name, value in context.items())
        if not share:
            continue
        case = ProductUnit(probabilistic_circuit=circuit)
        solved = equations.solve(model.usual | context)
        for name in order:
            value = solved[name]
            certain = SymbolicDistribution.from_probabilities_of_elements(variable=variables[name], probabilities={kinds[name](value): 1.0})
            case.add_subcircuit(subcircuit=leaf(certain, circuit))
        root.add_subcircuit(subcircuit=case, log_weight=math.log(share))
    causes = [variables[each] for each in roots]
    return CausalCircuit.from_probabilistic_circuit(
        circuit=circuit,
        marginal_determinism_tree=MarginalDeterminismTreeNode.from_variable_order(causal_variables=causes),
        causal_variables=causes,
        effect_variables=[variables[each] for each in order if each in equations.equations],
    )


def _shares(model: CausalModel, name: str, some: Mapping[str, float]) -> dict[str, float]:
    variable = model.variable(name)
    if variable.mechanism is not None:
        raise CausalError(f"How often {variable} is so follows from its mechanism.")
    known = {next(iter(model.values_from({name: value}).values())): often for value, often in some.items()}
    if any(often < 0 for often in known.values()) or not (total := sum(known.values())):
        raise CausalError(f"How often {variable} is so needs numbers from 0, and one above.")
    return {value: known.get(value, 0) / total for value in variable.values}
