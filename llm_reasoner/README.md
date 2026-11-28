# llm_reasoner

llm_reasoner answers a [krrood](../krrood) entity query language query on a robot action.
Given an action designator whose fields the query leaves open, it returns an executable
one. The values come from an orchestrator over sub-agents, one per subsystem, so that each
value rests on a subsystem rather than on a model's guess.

It is built up one feature at a time, and the sub-agents are still empty: a query that
leaves a slot open is refused with `OpenSlotsUnresolved`.

## Resolving a query

```python
from krrood.entity_query_language.factories import the, variable

from llm_reasoner.resolver.backend import LanguageModelBackend

backend = LanguageModelBackend()
(action,) = the(PouringAction)(source=variable(Body), tilt_angle=...).evaluate(
    backend=backend
)
```

`LanguageModelBackend` is a krrood `GenerativeBackend`. It reads the query's slots from the
queried class (types, docstrings, defaults and the candidates of each slot), hands the open
ones to its `orchestrator`, constructs an instance from each set of values the orchestrator
returns, and answers with the instances that meet the query's `where` conditions.

## The orchestrator and its sub-agents

`Orchestrator` holds one sub-agent per subsystem:

| Sub-agent | Reasons by |
|---|---|
| `GeneralKnowledgeSubAgent` | A language model held to the ontologies: what a kind of action needs |
| `BeliefStateSubAgent` | Lookups and algorithms on the believed world |
| `InnerWorldSubAgent` | A simulator |
| `EpisodicMemorySubAgent` | Recorded runs |
| `DocumentsSubAgent` | Published sources |

## Parts not connected yet

The package also holds what a sub-agent that asks a language model will need: the prompt
builder, the answer decoder with its rejections, the naming of candidates by token, and the
client interface. Nothing calls them for now. The backend that used them to resolve a query
in one model call is kept in [`doc/archive/direct_resolution`](doc/archive/direct_resolution).
