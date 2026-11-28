# llm_reasoner

llm_reasoner answers a [krrood](../krrood) entity query language query on a robot action.
Given an action designator whose fields the query leaves open, it returns an executable
one. The values come from an orchestrator over sub-agents, one per subsystem, so that each
value rests on a subsystem rather than on a model's guess.

It is built up one feature at a time. The orchestrator and its sub-agents are agents: each
is a language model with a role, tools and a conversation of its own. So far the belief
state is the only sub-agent, so only what the believed world tells can fill a slot. A slot
no sub-agent gives a value for is refused with `OpenSlotsUnresolved`. `AnthropicClient` asks a
live model; the tests script the models' turns, and two tests ask a live model where a key
is given.

## Resolving a query

```python
from krrood.entity_query_language.factories import the, variable

from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.backend import LanguageModelBackend

belief_state = BeliefState(world=world)
subagent = BeliefStateSubAgent(belief_state=belief_state, client=AnthropicClient())
backend = LanguageModelBackend(
    orchestrator=Orchestrator(subagents=[subagent], client=AnthropicClient())
)
(action,) = the(PouringAction)(
    source=variable(PouringCup), destination=variable(Bowl)
).evaluate(backend=backend)
```

`world` is a semantic digital twin world given from outside. The orchestrator and each
sub-agent are given a client of their own, which asks their model (see "The live model
client" below). `LanguageModelBackend` is a krrood `GenerativeBackend`. It reads the
query's slots from the queried class (types, docstrings, defaults and the candidates of
each slot), hands them to its `orchestrator` with the query in words, constructs an instance
from each set of values the orchestrator returns, and answers with the instances that meet
the query's `where` conditions.

## The orchestrator and its sub-agents

`Orchestrator` is an `Agent` (see "An agent" below) whose tools are its sub-agents. For each
query it starts a new conversation, and so does every sub-agent. Its model is told:

- the request in words,
- each open slot: its path, type, meaning, what it accepts and its default,
- each slot the query gives: a plain value as it is, an individual by the handle of the
  sub-agent holding it.

It is never told the candidates of a slot; it learns what exists only by asking. It asks a
sub-agent by calling the sub-agent's tool with a question in plain words, and gets back the
sub-agent's answer: the answer in words, its findings (each a handle or a value, with its
grade where it has one) and what is unknown.

It answers by calling `give_slot_values`, which accounts for every open slot exactly once:
filled with a value and the number of the call the value came from, or listed as unknown.
The answer is checked in code and refused, with the reason given to the model, when

- a slot is missing, named twice, or not an open slot of the query,
- a value is not one of the findings of the sub-agent answer it cites,
- a handle names no individual of that sub-agent, or names one that is not among the
  slot's candidates,
- a value is not of the slot's type.

An accepted value is read into the slot's own type: a handle becomes the individual it
names, an enum name its member, a number the declared number type. A slot left unknown
raises `OpenSlotsUnresolved` with the paths of the slots and what the orchestrator answered.
A sub-agent whose model runs out of turns or repairs ends the resolution with its own error.

A `SubAgent` is an `Agent` and at the same time a tool: it has a definition file telling the
orchestrator's model what it knows, and it says which individuals it holds and names.

| Sub-agent | Reasons by | State |
|---|---|---|
| `BeliefStateSubAgent` | Lookups and algorithms on the believed world | Built |
| General knowledge | A language model held to the ontologies: what a kind of action needs | Planned |
| Inner world | A simulator | Planned |
| Episodic memory | Recorded runs | Planned |
| Documents | Published sources | Planned |

`BeliefStateSubAgent` reads its role from `belief_state/prompts/role.md`, and its tools are
the belief state's catalogue over its world. It adds four rules to every agent's: handles
come only from its tools, it answers only what holds in the world now, it reports every
individual that fits what is asked, and a name is a label to recognise an individual by,
never a handle or a fact. A finding about an individual may cite the call that was asked
about it, also when that call returned nothing ("the robot holds nothing"). It is offered to the orchestrator as the tool
`ask_belief_state`. It can also be asked directly:
`subagent.ask(question="Where can the cup be poured into?")` returns an `AgentAnswer`, and
`subagent.handles.individual_of(handle=...)` gives the individual a handle names.

## The belief state

`BeliefState(world=world)` reads a semantic digital twin world that is given to it from
outside; it never builds or changes one. So far it finds the world's individuals by kind
(`belief_state.source.individuals_of(kind=...)`) and names them by handles that stay the
same across questions, such as `PouringCup#1` (`belief_state.handles_of(kind=...)`).

`belief_state.relations` answers the relations it computes about now, each by one predefined
query over the semantic digital twin's own predicates: `supporting_bodies`,
`things_resting_on`, `enclosing_bodies`, `contained_things`, `things_held_by_robot` and
`things_held_by_gripper`. A gripper holds a thing whose body is mounted under its tool
frame in the world's kinematic structure, as a pick-up mounts it; a thing that only lies
between the fingers is not held. Which arm reaches a thing is not answered: the semantic
digital twin no longer has an inverse kinematics solver to decide it with.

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

## Tools for a model

`llm_reasoner.tools` is what an agent's tools are made of. A `Tool` has a
`ToolDefinition`, read from a JSON file: its name, a description in labelled parts and the
JSON schema of its input. A `ToolBox` checks each call a model asks for against that schema
and runs it; a call that cannot be answered returns an error as data the model can correct.
`llm_reasoner.clients.conversation` holds a `Conversation` with a model and the interface of
a client that asks the model for its next turn, `ToolCallingClient`.

## An agent

`llm_reasoner.agent` holds `Agent`: a language model with a role, tools and a conversation of
its own. It is asked a question in words with `ask(question=)`; the model calls the agent's
tools as it sees fit, and the agent runs each call and shows the result under a number,
`{"call": 1, "result": ...}`. The model answers by calling the tool `give_answer`, defined
in `tool_definitions/give_answer.json`, with three parts:

- `answer`: the answer in words,
- `findings`: every handle and value the answer rests on, each with the number of the call
  whose result holds it; one finding holds one handle or one value,
- `unknown`: whatever the question asks that the tools do not tell.

The agent checks every finding against the result it cites and returns an `AgentAnswer` whose
findings carry the tool call, and the evidence grade where the tool stated the value with
one. An answer is refused, with the reason given to the model as data, when it is written as
text, given beside other calls, or holds a finding that cites no call, cites a failed call,
or states a value the cited result does not hold. A refused answer is sent back
`max_repairs` times (once by default) before `AnswerRepairsExhausted` is raised;
`ToolTurnsExhausted` is raised when the model takes `max_turns` turns without an accepted
answer. Questions are asked in one conversation until `start_conversation()` begins a new
one.

An agent's subclass may give it another answer tool and further checks: the orchestrator's
answer names a slot with every finding.

## The live model client

`llm_reasoner.clients.anthropic_client.AnthropicClient` is a `ToolCallingClient` over
Anthropic's Messages API. For each turn it sends the whole conversation with the tools on
offer and reads the model's text and tool calls from the response. It finds its credentials
in the environment (`ANTHROPIC_API_KEY`).

| Field | Default | Meaning |
| --- | --- | --- |
| `model` | `claude-opus-5-5` | the model asked |
| `max_tokens` | 16000 | the most tokens of one turn; a turn cut off there raises `ModelTurnTruncated` |
| `effort` | the model's own | how thoroughly the model works |
| `falls_back_on_refusal` | on | the service asks another model within the same request when the first declines (a feature in preview) |

Every agent is given its own client, so the orchestrator and each sub-agent can be asked
with a different model. A request the model declines raises `ModelRefusedToAnswer`. The
client keeps what the service returned for each of the model's turns and sends it back
unchanged, and it marks the system prompt, the tools and the conversation so far to be kept
by the service, so later turns reread them at a fraction of the price.
`client.usage_per_turn` holds the tokens of every turn.

Two tests ask a live model and are skipped unless `ANTHROPIC_API_KEY` is set: one agent
adding two numbers, and the resolution of a cup and a bowl on the pouring scene.

## The belief state's tools

`llm_reasoner.belief_state.tools` gives a model the belief state as sixteen tools, one per
capability, each defined by a JSON file in `belief_state/tool_definitions/`.
`BeliefStateToolCatalogue(belief_state=...).tools()` builds them over one belief state.

| Tool | Takes | Answers |
| --- | --- | --- |
| `list_kinds` | nothing | the kinds of individual the world holds, each with how many |
| `list_individuals` | a kind name | the individuals of the kind, each with a handle |
| `describe_individual` | a handle | pose, extent, mass, stated contents, holding hand; the facts missing |
| `list_supporting_bodies` | a handle | the bodies it rests on |
| `list_things_resting_on` | a handle | the things resting on it |
| `list_enclosing_bodies` | a handle | the bodies it lies inside |
| `list_contained_things` | a handle | the things lying inside it |
| `list_things_held_by_robot` | a robot's handle | the things the robot holds |
| `list_things_held_by_gripper` | a gripper's handle | the things the gripper holds |
| `list_pour_destinations` | a handle | the containers it can be poured into |
| `derive_container_capacity` | a handle | the volume the container holds |
| `derive_fill_volume` | a handle | how much it holds now |
| `derive_container_height` | a handle | how tall it is |
| `derive_mouth_height_above_hand` | a handle | how far its mouth lies above the holding hand |
| `derive_reach_distance` | a handle, an agent's handle | how far its opening is from the agent |
| `derive_flow_onset_tilt` | a handle, a tilt direction | the tilt from which it lets its contents out |

An individual is answered with its handle, its kind and the name the world gives it, such
as `{"handle": "Body#1", "kind": "Body", "name": "apartment/island_countertop"}`. A fact or
a quantity is answered as its `value` with its `grade`, `unit`, `method` and `sources`, so
an agent's finding that cites it carries the grade.

A tool raises nothing for a call it cannot answer. A handle never given out, a handle of a
kind the tool does not ask about, a kind the world has none of and a quantity resting on a
fact that is not known are each answered with the error the capability would raise, as
data: its name, what is wrong and how to correct the call.

The loads of holding a container (grip force, wrist torque) have no tool: they need a
density, a friction and a way of holding that the world does not give.

## Parts not connected yet

The package also holds the parts that resolved a query in one model call: the prompt
builder, the answer decoder, the naming of candidates by token, and the client interface of
a single completion. The orchestrator uses a few pieces of them (the keys of a slot's entry,
how a default is written, the rejections of a slot, the reading of plain values); nothing
calls the rest for now. The backend that used them is kept in
[`doc/archive/direct_resolution`](doc/archive/direct_resolution).
