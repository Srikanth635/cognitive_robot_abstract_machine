# llm_reasoner

llm_reasoner answers a [krrood](../krrood) entity query language query on a robot action.
Given an action designator whose fields the query leaves open, it returns an executable
one. The values come from an orchestrator over sub-agents, one per subsystem, so that each
value rests on a subsystem rather than on a model's guess.

It is built up one feature at a time. So far only the belief state's sub-agent answers
anything: a slot asking for an individual is resolved when exactly one individual of its
kind lives in the believed world. Any other open slot is refused with
`OpenSlotsUnresolved`, which names the candidates left.

## Resolving a query

```python
from krrood.entity_query_language.factories import the, variable

from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.backend import LanguageModelBackend

belief_state = BeliefState(world=world)
backend = LanguageModelBackend(
    orchestrator=Orchestrator(subagents=[BeliefStateSubAgent(belief_state=belief_state)])
)
(action,) = the(PouringAction)(
    source=variable(PouringCup), destination=variable(Bowl)
).evaluate(backend=backend)
```

`world` is a semantic digital twin world given from outside. `LanguageModelBackend` is a
krrood `GenerativeBackend`. It reads the query's slots from the queried class (types,
docstrings, defaults and the candidates of each slot), hands the open ones to its
`orchestrator`, constructs an instance from each set of values the orchestrator returns, and
answers with the instances that meet the query's `where` conditions.

## The orchestrator and its sub-agents

`Orchestrator` asks its sub-agents typed questions and merges their answers itself; a
sub-agent knows nothing of the designator being resolved. Each kind of question has an
interface of its own, which the sub-agents answering it implement. The first is
`FindsIndividuals`: asked `IndividualsOfKind`, it answers `IndividualsFound`, each individual
with its handle. Every question asked is kept with its answer in
`orchestrator.answered_questions`.

| Sub-agent | Reasons by | Answers so far |
|---|---|---|
| `BeliefStateSubAgent` | Lookups and algorithms on the believed world | Which individuals of a kind exist |
| `GeneralKnowledgeSubAgent` | A language model held to the ontologies: what a kind of action needs | Nothing yet |
| `InnerWorldSubAgent` | A simulator | Nothing yet |
| `EpisodicMemorySubAgent` | Recorded runs | Nothing yet |
| `DocumentsSubAgent` | Published sources | Nothing yet |

`Orchestrator()` holds the four sub-agents that need nothing to be made; the belief state's
is given with its world.

## The belief state

`BeliefState(world=world)` reads a semantic digital twin world that is given to it from
outside; it never builds or changes one. So far it finds the world's individuals by kind
(`belief_state.source.individuals_of(kind=...)`) and names them by handles that stay the
same across questions, such as `PouringCup#1` (`belief_state.handles_of(kind=...)`).

`belief_state.relations` answers the relations it computes about now, each by one predefined
query over the semantic digital twin's own predicates: `supporting_bodies`,
`things_resting_on`, `enclosing_bodies`, `contained_things`, `things_held_by_robot` and
`things_held_by_gripper`. Which arm reaches a thing is not answered: the semantic digital
twin no longer has an inverse kinematics solver to decide it with.

`belief_state.composites` answers recurring questions that join several relations in one
query. So far: `pour_destinations(source=...)`, the containers other than the source that
rest on a body and that no robot holds.

`belief_state.facts` gives the physical facts of an individual by handle: its pose, the
extent and digest of its surface, its mass, and where the gripper holding it is. Each value
carries its evidence grade and how it was obtained: what the world holds is *Observed*, and
what the scene states is *Stated*. A scene's statements, such as that a cup is half full of
milk, are given to the belief state with its world:
`BeliefState(world=world, statements=SceneStatements(contents=[...]))`.

`belief_state.derived` gives the quantities computed from those facts, each graded
*Derived* with its unit, its method and the surface it was measured on:
`container_capacity`, `fill_volume`, `container_height`, `mouth_height_above_hand`,
`reach_distance` and `flow_onset_tilt`. A container's capacity and the tilt at which a
liquid starts to flow out are derived from its mesh on a voxel grid. `HoldingLoads` computes
the grip force and wrist torque of holding a filled container, for a density, a friction and
a way of holding that the caller gives.

## Parts not connected yet

The package also holds what a sub-agent that asks a language model will need: the prompt
builder, the answer decoder with its rejections, the naming of candidates by token, and the
client interface. Nothing calls them for now. The backend that used them to resolve a query
in one model call is kept in [`doc/archive/direct_resolution`](doc/archive/direct_resolution).
