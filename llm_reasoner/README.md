# llm_reasoner

llm_reasoner answers a [krrood](../krrood) entity query language query on a robot action.
Given an action designator whose fields the query leaves open, it returns an executable
one. The values come from an orchestrator over sub-agents, one per subsystem, so that each
value rests on a subsystem rather than on a model's guess.

It is built up one feature at a time. The orchestrator and its sub-agents are agents: each
is a language model with a role, tools and a conversation of its own. So far the belief
state and the general knowledge are the sub-agents so far: the first tells what the believed
world holds, the second what an action of a kind needs. Only the belief state gives values
that can fill a slot. A slot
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
| `GeneralKnowledgeSubAgent` | What the ontologies state of a kind of action; later also what a model writes, held to them | Built for what the ontologies state |
| Inner world | Simulating the believed world | The mirror for Isaac Sim, and a process of its own in which a hypothetical world of it is spawned and actions of the robot are run; no sub-agent yet |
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

## The inner world

The inner world replicates the world as the robot believes it with the physics a
simulator needs. So far it holds the mirror for Isaac Sim and the step that makes a world
fit for physics.

`IsaacMirror` (`inner_world/isaac_mirror.py`) is built from a believed world and a
directory. When it is first looked at, it copies the world, makes the copy ready, and
writes the copy as a USD scene into the directory, `believed_world.usdc`, with the images
its meshes are painted with beside it. Its `world` is the ready copy: every entity of the
believed world has one of the same id in it, below the root body the scene's writer puts on
top. Its `scene_file` is the file Isaac Sim loads. No time passes in the mirror, nothing is
simulated in it, and the believed world is left as it is. Writing the scene needs USD's
Python modules (`usd-core`), not Isaac Sim.

The mirror follows the believed world. A change of its state, a joint or an object moved,
is made in the copy at once (`inner_world/world_correspondence.py` knows what of the copy
stands for what); when the scene is next asked for, the scene the mirror keeps open is put
in that state and saved to the same file, without being written anew. A change of the
world's structure, or a move of something the copy holds in place, makes copy and scene
anew when the mirror is next looked at, the scene again in the same file. `stop()` leaves
the mirror as the believed world is then.

`IsaacHypotheticalWorld` (`inner_world/isaac_hypothetical_world.py`) is a world in which
time passes. `from_mirror` copies the mirror's world and its scene file, loads the copy of
the scene in Isaac Sim, and puts every joint and object where the mirror has it; its
`simulation` then steps Isaac Sim's PhysX, and its `world` is read back from it after each
step. What happens in it reaches neither the mirror nor the believed world, and a later
change of the believed world does not reach it. `stop()` ends the simulation and removes
its scene. Its module imports Isaac Sim, so it can be imported only in a process that has
started Isaac Sim, and Isaac Sim holds one scene per process.
`from_mirror(..., filling=LiquidFilling(container_id=..., fill_share=...))` first fills a
container with a liquid (`inner_world/liquid.py`, `inner_world/isaac_liquid.py`): PhysX fluid
particles, 3 mm apart by default, written into the copy of the scene in the space the
container's convex collision parts enclose, passing through the robots' end effectors. Such a
world is solved on the GPU at steps of 1/600 s, and particles that reach the floor are held
still below it.

`ActionRunner` (`inner_world/action_runs.py`) runs actions of a robot in a hypothetical
world, one after the other, each from where the one before left the world. `run_action`
leaves the world to settle for a second, has coraplex perform a copy of the action bound to
the hypothetical world under physics, with collision avoidance on and the robot allowed to
touch the floor and itself, and returns an `ActionRun`: the action as it was run, coraplex's
outcome, which holds why the action failed if it did, the simulated seconds it took, and
its `Trajectory` (`inner_world/trajectories.py`): where every degree of freedom of the
world, joints and free objects alike, was at the start, before every control tick and at the
end.
It also holds the `DetectedEvent`s of the run (`inner_world/run_observations.py`): segmind's
detectors watch the objects lying free, ticked every half second of simulated time, and each
event keeps its segmind kind (contact, support, motion, pick-up, placing, insertion, …), the
second it was detected at and the ids of the bodies involved.
In a world with a liquid the run also holds its `LiquidFlow`: every 0.1 s of simulated time,
how many particles each container held and how many none did.
If the action failed, the run also holds a `FailureDetail` (`inner_world/failure_details.py`):
the kind of failure, its message, the actions that had started but not succeeded, and what the
failure says of its cause as data referring to the world by ids — the tasks that stalled, the
bodies that came too close with their distances, the solver's status, the time limit, or the
nodes that did not finish.
The action is given on the believed world and left as it is; a pose among its parameters
keeps the reference frame it was given with, since rebinding an action leaves poses alone.

Isaac Sim cannot be loaded into the reasoner's own process, so the reasoner starts a
process for it. `HypotheticalWorldProcess` (`inner_world/hypothetical_world_process.py`) is
launched under the interpreter the environment variable `LLM_REASONER_ISAAC_PYTHON` names,
and kept running. `spawn_hypothetical_world(mirror=...)` sends it the mirror's scene file
and the mirror's ready world written out as data (`inner_world/serialized_world.py`; the
shapes' contact categories are left out, which the scene holds), and the process holds a
hypothetical world of them in place of the one before. `run_action(robot=..., action=...)`
sends an action by the ids of what it refers to
(`inner_world/entity_referencing_pickle.py`) and returns an `ActionRunReport`: whether it
succeeded, the failure detail if not, the simulated seconds it took, the trajectory, the
detected events and the liquid flow. `spawn_hypothetical_world` takes a `filling` too.
On the other side `inner_world/hypothetical_world_server.py` answers these requests, after
`inner_world/isaac_process_launch.py` started Isaac Sim; the messages are in
`inner_world/process_messages.py`. A request the server cannot answer ends the process, and
its output stays in a log file the error names.

A process given a `RunStore` (`inner_world/recorded_runs.py`) as `run_store` keeps every
run there as a `RecordedRun`: when it started, the world and filling it ran in, the action
bound to that world, and the report. `RunStore.from_environment()` opens the database the
environment variable `LLM_REASONER_RUN_DATABASE` names, and `read_recorded_runs()` returns
the runs in the order they were kept. The ORM interface (`orm/ormatic_interface.py`) builds
on coraplex's and is generated by `scripts/generate_orm.py`.

A model tries actions through the inner world's tools (`inner_world/tools.py`, defined in
`inner_world/tool_definitions/`): `list_action_kinds` and `describe_action_kind` tell every
kind of coraplex action and what to state for each field (`inner_world/action_kinds.py`:
an individual by handle, a kind or plain value as the resolver reads it, or a pose in the
frame of a body); `list_field_candidates` gives the handles a field takes. `try_actions`
runs the trials asked for together (`inner_world/trials.py`), each a hypothetical world
spawned from the mirror, optionally with a container filled, and its actions one after
another until one fails, summarised with handles and liquid shares; `read_trial` gives a
trial's events and samples.
`TrialRunner` numbers and keeps the trials; `ProcessTrialRunner` runs them in its processes, as many at the same time as it has (`ProcessTrialRunner.launch(process_count=...)`, one by default).

`InnerWorldSubAgent` (`inner_world/subagent.py`) is the sub-agent an orchestrator asks
these questions in words, by `ask_inner_world`: its role (`inner_world/prompts/role.md`)
has it plan its trials, and its rules have it name individuals by the belief state's
handles, answer only what its trials showed, and report an outcome as what happened in a
hypothetical world.

A world built for planning leaves open what physics needs. `PhysicsReadiness`
(`inner_world/physics_readiness.py`) supplies it, changing the world it is given:

- a structure hanging loose from the root, such as the apartment or the robot's odometry,
  is fixed where it is;
- an object lying free below another body is attached to the root, where a simulator lets
  a body move freely;
- the base of every robot gets the servos of its drive;
- a joint of a robot that no servo drives is held by dry friction;
- a container is split into convex parts, remembered for the process
  (`inner_world/remembered_convex_parts.py`), so that its opening stays free;
- an object lying free that states no inertial is weighed as a solid of one density
  filling its collision shapes;
- the parts of structures do not collide with one another, and the joints of structures
  resist motion.

It names no robot, room or object, and it is tested on the PR2 in the apartment with a
bowl and a cup, `Pr2InApartmentWithBowlAndCup` of `world_source/pr2_apartment.py`.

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

## The ontologies

`llm_reasoner.ontology` holds the terms every subsystem speaks: 65 ontologies in
`ontology/ontologies/`, all under DOLCE+DnS Ultralite (`DUL.owl`).

| Directory | Holds |
| --- | --- |
| `core/` | what the description of an action contains, where knowledge comes from, what a run is |
| `aspects/` | 17 aspects of an action, such as phases, conditions, physical models, failure diagnosis |
| `domains/` | 7 domains, such as object manipulation and material transfer |
| `actions/` | one profile for each of 33 actions: its roles, its quantities and the field each fills |
| `compositions/`, `integrations/` | composite actions, and modules joining the others |
| `*/shapes/` | SHACL shapes stating the structural rules of the modules beside them |

`OntologyRegistry.from_shipped_files()` names the file of every ontology by its IRI, read
from `ontology-registry.json`, so an import is resolved to a shipped file and nothing is
fetched. `OntologyGraph.from_ontology(registry=, ontology_iri=)` reads an ontology with
everything it imports into one `rdflib` graph, as stated and with nothing inferred, and
gives the IRIs read and a `version` that changes whenever one of the files does. The
pouring profile, `ShippedOntology.POURING_ACTION`, reads as 28 ontologies.

Not shipped here: the OWL generated from the Python classes of the workspace packages, and
the alignment that imports it.

### The control of an action through its phases

`sensorimotor-events.ttl` describes how an action is controlled through its phases, after
Flanagan, Bowman and Johansson (2006): a phase ends at a mechanical event that is its
sub-goal, what is sensed at that event is predicted and compared with what is sensed, and
a mismatch leads away from the ordinary progression.

- An `EventBoundarySpecification` is the transition from one phase to the next, and states
  the event it is: its `eventKind` (a kind such as `FlowStarted`, `TiltEnded`,
  `ContactStarted` or `ContactEnded`), what it `happensTo`, and what else it `involves`.
  The first two are required. The sub-goal of a phase is the event of the one boundary
  leaving it; a shape refuses two boundaries leaving one phase.
- A `ControlPointSpecification` sits at a boundary and holds what is expected to be
  sensed there, each expectation with its modality and, under `predictionBasis`, the
  quantities it is predicted from. Its `mismatchTransition` is the transition a mismatch
  leads to, which a shape requires to be a recovery or a failure.
- The kinds of event are those of `action-execution.ttl`, so that an event a description
  expects and an event detected in a run are of the same kinds.

The pouring profile states, for each of its kinds of phase, the kind of action it is a
phase of (`pt:actionKind`, here `mt:Pouring`) and the kind of event a phase of the kind
begins and ends at, which the generated vocabulary carries as `PhaseKind.action_kind`,
`beginning_event_kind` and `ending_event_kind`. The role the event happens to is an
annotation, which the generated vocabulary does not carry.

## The generated vocabulary

`llm_reasoner.ontology.vocabulary` holds the ontologies' classes as Python, so that what
the ontologies describe is queried through the entity query language like the believed
world.

- `generated/` holds 64 modules, one per ontology, in one package per family
  (`generated/pouring/pouring_action.py`). An ontology class is a dataclass carrying its
  ontology class, its restrictions and one field per property; a class whose members are
  named individuals, such as the named quantities, is an enumeration. The modules are
  generated, never edited: `python -m llm_reasoner.ontology.vocabulary.translation` writes
  them, and a test fails when one differs from what its ontology generates now.
- The generated terms also carry how they are tied to the action the robot executes. A
  quantity has `field_links` (the fields that take its value), a role class has
  `term.field_links` (the field whose value fills it), a description class has
  `term.excluded_fields`, and a task of `ActionKind` has `executing_classes` (the classes
  of executed action that carry it out). Each names the ontology stating it.
- `terms.py` and `properties.py` are what the generated classes stand on. A field's
  descriptor applies what the ontology entails of its property: the values of a
  sub-property are values of its super-property, and a symmetric property holds both ways.
- `modules.py` derives the modules and their order from the registry: each ontology comes
  after those it imports.
- `lookup.py` finds things by IRI: `Vocabulary.from_shipped_ontologies()` gives the class
  or enumeration of a term (`definition_named`), the member of an individual (`members`),
  and the values a class entails (`entailed_values`).
- `linked.py` reads the classes the foundational ontology declares and the hierarchy the
  classes are told to form.

`llm_reasoner.ontology.representation` moves between objects and graphs. A set of
vocabulary objects is a `DecodedHypothesis`; `GraphWriter(namespace=...).write(hypothesis=)`
writes each object as an individual of its ontology class with its property values, and
`GraphReader().read(graph=)` reads such a graph back into objects of the most specific
class, keeping the statements no field stands for. A concept of a linked ontology is
written as an anonymous instance of its class.

```python
definitions = vocabulary.partition_named(name="ParameterDefinition")
quantity = variable(definitions, domain=list(definitions))
an(
    entity(quantity).where(
        quantity.declaring_ontology_iri == ShippedOntology.POURING_ACTION,
        quantity.required_origin == published_source,
    )
).evaluate()  # the density and the viscosity of the poured material
```

## Checking a description

`llm_reasoner.ontology.acceptance` holds the rules a description has to pass before it
is kept. A description is a set of fragments, instances of the generated vocabulary.
`OntologyRulesSuite.from_vocabulary(vocabulary=...).violations(fragments=[...])` checks
three rules and returns a `Violation` for each failure, naming the rule, the fragment at
fault, the reason in words and a severity:

| Rule | What it checks |
| --- | --- |
| `RestrictionsHold` | every fragment meets the restrictions and definitions its ontology classes state, read closed-world: a value that is absent counts as missing |
| `RangesHold` | every value is of the type its property allows |
| `ShapesHold` | the SHACL shapes in the `shapes/` directories beside the ontologies, validated with `pyshacl`, for rules relating several fragments |

`ClosedWorldMembership(vocabulary=...)` decides which entities belong to a class
expression, with queries in the entity query language. A shape result about a term of the
ontologies themselves, not about a fragment, is left out. One shape, `PhaseMotionShape`,
needs the class hierarchy of the motion tasks, which is in the ontologies generated from
the Python classes and not shipped here, so it cannot judge a motion yet.

## General knowledge: the profile of an action

`llm_reasoner.general_knowledge` holds what an action of a kind needs, whatever the scene.
So far it reads what the ontologies already state; no model is asked.

`ActionProfiles(registry=...).profile_of(action_class_name="PouringAction")` finds the
profile of an executed action by the name of its class and returns an `ActionProfile`:

- `roles`: each with its definition, the more general role it specialises, the kind of
  thing that may fill it, and the field of the executed action its filler is given through,
- `quantities`: each with its definition, its unit, where its value has to come from (a
  measurement of geometry, a physics simulation, a published source, a derivation, the
  request, or a language model) and the field that takes its value,
- `phase_kinds`: the kinds of phase the action goes through,
- `excluded_fields`: the fields no description covers, which the executing system chooses.

The roles, quantities and kinds of phase are found by predefined queries in the entity
query language over the generated vocabulary, the same way the belief state is queried.
`ProfileQueries(vocabulary=...)` holds them: `declared_members(partition=, ontology_iri=)`
answers the members of an enumeration, such as `ParameterDefinition` or `PhaseKind`, one
ontology declares, and `declared_specialisations(general_iri=, ontology_iri=)` the
generated classes it declares under a class, such as the roles. A quantity's unit and
required origin, and what may fill a role, come from those members and classes.

The executed action is queried the same way: `executing_classes(ontology_iri=)` and
`described_executing_classes()` answer the classes of executed action carrying out a task,
`task_carried_out(executing_class=)` the task, `stated_field_links(field_links=,
ontology_iri=)` the ties to fields one ontology states of a role or a quantity, and
`excluded_fields(ontology_iri=)` the fields left aside. Only the texts explaining a term
(labels and definitions) and a profile's version are still read from the ontology files.

All 33 actions have a profile with their roles and fields. Only pouring states quantities
(31) and phase kinds (5) so far. A field is named by its IRI in the ontologies, such as
`hasTiltAngle`; the Python field it stands for is not resolved here.

`llm_reasoner.general_knowledge.tools` gives a model these lookups as five tools, each
defined by a JSON file in `general_knowledge/tool_definitions/` and built by
`GeneralKnowledgeToolCatalogue(profiles=...).tools()`:

| Tool | Takes | Answers |
| --- | --- | --- |
| `list_described_actions` | nothing | the actions the ontologies describe, each with its task |
| `describe_action` | an action | its task, the names of its roles and phase kinds, how many quantities, the excluded fields |
| `list_action_roles` | an action | each role with its definition, what may fill it and the field it is given through |
| `list_action_quantities` | an action | each quantity with its definition, unit, required origin and field |
| `list_action_phase_kinds` | an action | each kind of phase with its definition |

An action is named by the name of its class, such as `PouringAction`; a name no profile
describes is answered with the described actions, as data. A term is answered by its name
within its ontology, a unit by its IRI. A field is answered twice: as the ontologies name it
(`hasTiltAngle`) and as the class of the executed action names it (`tilt_angle`), derived by
the rule the ontologies of the Python classes are written with. No tool gives a value.

`GeneralKnowledgeSubAgent(profiles=..., client=...)` is the sub-agent over these tools,
offered to the orchestrator as `ask_general_knowledge`. Its role is read from
`general_knowledge/prompts/role.md`, and it adds three rules to every agent's: an action is
named by its class, it answers only what the ontologies state and lists scene facts and
values as unknown, and it writes terms exactly as its tools return them. It holds and names
no individual.

With both sub-agents, an orchestrator resolving a `PouringAction` asks the general
knowledge what the action's fields stand for and where a value has to come from, and the
belief state which things there are. A value whose required origin no sub-agent serves yet,
such as the tilt angle, is left open and the query refused with `OpenSlotsUnresolved`.

## The description of an action

`llm_reasoner.general_knowledge.description` holds the description of a kind of action as
one object: an instance of the generated description class of the action's task, such as
`PouringDescription`, with the fragments it is made of. It is a stereotype, holding for
every scene, and it is where every view of the action is stated: its phases, the events
ending them, its forces, its causal model and so on.

`ActionStereotypes(profiles=...).stated_stereotype(action_class_name="PouringAction")`
builds it from what the action's profile declares, without asking a model: the task, one
`RoleSpecification` per role, one `ParameterSpecification` per quantity, naming the
quantity and giving no value, and one `PhaseSpecification` per kind of phase. The class to
instantiate is found by `ProfileQueries.description_class(task=)`, the generated class
whose own ontology class fixes the task. `to_hypothesis()` gives the stereotype as a
hypothesis, which is written as a graph and read back like any other.

`StereotypeSuite.from_vocabulary(vocabulary=...).assess(stereotype=)` checks it against
the ontologies' rules and returns a `StereotypeAssessment`:

- `open_parts`: what the ontologies require of the description that it does not state
  yet, each an `OpenPart` naming the fragment, the field, the generated class required
  and the requirement in words. For pouring there are 34, such as a phase structure,
  event boundaries, control points, a force-dynamic description, a causal model and a
  failure profile. These are what a model is to write.
- `faults`: what it states against a rule. A named quantity given a value is one
  (`QuantitiesLeftOpen`), since a value belongs to a measurement or a simulation; a
  quantity without a value is neither a fault nor an open part.

`StereotypeQueries(stereotype=...)` finds, in the entity query language, the fragment
stated for a declared term: `parameter_naming(quantity=)`, `phase_of_kind(phase_kind=)`
and `role_specification(role_class=)`.

All 33 described actions give a stereotype without a fault. Nothing reads the stereotype
at run time yet.

### A model writing one view

A view of an action is written as a slice. A `DescriptionSlice` names the fields of the
description it fills, each with the classes the field has to hold a fragment of
(`SlicePart`), a brief telling the model what the view is, and every class the model may
state. Naming the classes keeps a slice small: every class of the vocabulary is reachable
from every other, so a field holding fragments of a class the slice does not name is left
out of what the model is shown.

`SliceWriter(profiles=..., client=..., suite=...).write(stereotype=, description_slice=)`
asks a model for the slice and returns a `WrittenSlice` with the fragments stated, the
model and the number of repairs; the stereotype then holds the fragments.

- `AnswerFormat` reads the format from the generated classes: per class its fields, what
  each takes (a fragment of which classes, an enumeration member, a concept, a number, a
  truth value or text), whether it takes several, and what the ontologies require of the
  class. An open value partition offers only the members the action's ontology and those
  it imports declare.
- The model states a flat list of fragments through the tool
  `state_description_fragments`, each with an id, a type and its fields. A fragment
  refers to another by id, and to a fragment the stereotype holds already by that
  fragment's name, such as `PouringSourceRole_filler` or `PouringTiltAngle`; it is told
  those under `<given>` and never states them again.
- `FragmentDecoder` reads the statement into linked instances, and `SliceJudge` puts
  them into the description and assesses the extended stereotype. A statement is refused,
  with every problem named by fragment, when it cannot be read, leaves out a required
  class, states a fragment nothing refers to, leaves a stated fragment incomplete, or
  breaks a rule. A refused statement leaves the stereotype as it was. A statement is
  refused only for the faults it brings: a fault the description had before, such as a
  part kept from before a rule existed, is not held against it.
- `StatementDialogue` is the loop of stating, refusing and repairing.

A slice may also give fields to fragments the stereotype holds already
(`ExtendedFields`), such as the conditions of its phases: the model states an entry with
the given fragment's id and type and only those fields, and a field stated already may not
be stated anew. A fragment nothing else refers to may be written in place inside the field
holding it, without an id; it is then named after the fragment and the field. The model is
also told, under `<members>`, what each member of an enumeration it may use means and what
the ontologies tie it to, such as the arguments of a relation. A slice names the fields
left out of what the model is shown (`left_out_fields`), which a class requiring one still
gets.

`DescriptionViews.phases` is the slice of the phase view (`views.py`, brief in
`prompts/phase_view_brief.md`): a phase structure, the event boundaries and the control
points, stated with 20 classes, and the conditions and expected outcome of the given
phases. A shape now requires a relation pattern to bind each argument of its relation
once and no other. Asked live, Sonnet 5.5 wrote the phase view of a pouring in one
statement that needed no repair: 68 fragments, the five phases in order, an event with
what it happens to at each boundary, what is sensed there in which modality and from which
quantities it is predicted, and a recovery or a failure for each mismatch.

### Keeping a description

`DescriptionStore(directory=..., vocabulary=...)` keeps a description on disk: the
stereotype with every slice written into it as a graph in the ontologies' terms, beside a
`DescriptionRecord` naming the action, the version of its profile and, per slice, the model
that wrote it and the repairs it took. `get(record_id=)` reads it back as a
`KeptDescription`, every fragment under the name it was stored by. The directory is given
by the caller; the package holds none. `RecordStore` is the part that keeps a graph beside
its record, whatever the graph describes.

`DescriptionKnowledge(writer=..., store=...).current_description(action_class_name=,
description_slices=)` gives the description with the slices asked for. It reads the newest
description kept for the action and the version its profile states now, asks a model only
for a slice that description lacks, and keeps the description anew after each slice
written, under a new record, so earlier ones stay. Asked for no slice with nothing kept,
it gives what the ontologies state and keeps nothing.

### The phase view and its questions

`PhaseQueries(stereotype=...)` answers, in the entity query language, how an action is
controlled through its phases, once a phase view is stated in the stereotype:

| Question | Query |
| --- | --- |
| Which phases does the action go through, in which order? | `phases_in_order()` |
| Where does it end, succeeded or given up? | `final_phases()` |
| Which event ends a phase, and so is its sub-goal? | `subgoal_boundary(phase=)` |
| Which event does a phase begin at? | `boundaries_entering(phase=)` |
| Which boundaries are events of a kind? | `boundaries_of_kind(event_kind=)` |
| Which events happen to a thing or involve it? | `boundaries_concerning(concerned=)` |
| What is expected to be sensed at an event? | `expectations(boundary=)`, `control_points(boundary=)` |
| Which events are sensed in a modality? | `boundaries_sensed_by(modality=)` |
| Which events are not sensed at all? | `unmonitored_boundaries()` |
| Which quantities is what is sensed predicted from? | `prediction_quantities(boundary=)` |
| Which events does a quantity help to predict? | `boundaries_predicted_from(quantity=)` |
| What does a mismatch at an event lead to? | `mismatch_transitions(boundary=)` |
| Which recoveries or failures leave a phase? | `transitions_leaving(phase=, transition_type=)` |

What has to hold on entering, during and for leaving a phase, and what a phase is
expected to bring about, are the phase's own fields. A query that needs the phase
structure raises `ViewNotStated` on a stereotype without one.

`material-transfer.ttl` has two relations for material in flow, `FlowingOutOf` and
`FlowingInto`, which the conditions of a pouring's phases need.

The tests ask a view of a pouring written by hand
(`test/llm_reasoner_test/general_knowledge_test/pouring_phase_view.py`), which the
ontologies' rules accept, and replay it as a model's statement.

### The sub-agent reading the phase view

`GeneralKnowledgeSubAgent(..., description_knowledge=DescriptionKnowledge(...))` also has
the tools of `PhaseToolCatalogue(knowledge=...)`, each defined by a JSON file in
`general_knowledge/tool_definitions/`:

| Tool | Takes | Answers |
| --- | --- | --- |
| `list_action_phases` | an action | the phases in order, each with the event it ends at, what that happens to and involves, and the phase it leads on to; the phases the action ends in |
| `describe_phase` | an action, a phase | what holds on entering, throughout and for leaving the phase, its expected outcomes, the events it begins and ends at, and every way out of it |
| `list_phase_sensing` | an action | per event: what is expected to be sensed, in which modalities, from which quantities it is predicted, what counts as a mismatch and what it leads to; the events nothing is sensed at |
| `compare_phase_events` | an action | per phase: the event the ontologies state for its kind, the event the model stated, and whether they agree |
| `list_open_description_parts` | an action | the views written so far, the parts of the description still open, and the kept parts that break a rule, each with the rule and the reason |

The first four have the phase view written on their first call for an action and read it
from the store afterwards; the last asks no model. What a model stated is answered with
the grade `Generated` and the model's name. `DescriptionWording` puts a condition into
words: a thing by the role it fills, a quantity by its name, as in
`FlowingOutOf(material: PouringThemeRole, source: PouringSourceRole)` or
`DeliveredAmount >= TargetAmount`.

The events the ontologies state by hand for a kind of phase (`PhaseKind.ending_event_kind`,
`beginning_event_kind`) are for comparison only: they are never given to the model that
writes the view and never checked as a rule.

### The force-dynamic view

`force-dynamics.ttl` describes, after Talmy (1988), how the things of an action stand to
one another with respect to force. A `ForceDynamicDescription` has an agonist and an
antagonist, each an entity with what it tends toward by itself, says which of the two
prevails and what becomes of the agonist, and names the phases it holds in. Two shapes
hold a pattern together: what becomes of the agonist follows from who prevails, and the
two participants are different entities.

`DescriptionViews.force_dynamics` is the slice a model writes it by (brief in
`prompts/force_dynamics_view_brief.md`), and `ForceDynamicQueries(stereotype=...)` asks it:
`patterns()`, `patterns_at(phase=)`, `patterns_about(agonist=)`,
`patterns_opposed_by(antagonist=)`, `patterns_resulting_in(result=)`, and `shifts()`, which
joins it with the phase view: the events between two phases at which what becomes of one
agonist changes.

| Tool | Takes | Answers |
| --- | --- | --- |
| `list_force_dynamics` | an action | each pattern: what becomes of the agonist, both participants with their tendencies, which prevails, the phases and the condition it holds under |
| `list_force_dynamic_shifts` | an action | each event at which an opposition turns over, with the phases it lies between and both sides |

### The image-schema view

`image-schemas.ttl` describes, after Johnson (1987) and Lakoff (1987), the spatial
patterns an action is understood through: a `ContainmentSchema` (container, content), a
`SourcePathGoalSchema` (source, goal, theme and the places passed, each a `PathElement`
with its rank), a `SupportSchema` and a `ContactSchema`. Every schema names the phases it
holds in (`atPhase`). Two shapes hold a schema together: the two things a containment, a
support or a contact relates are different, and no two places of a path share a rank.

`DescriptionViews.image_schemas` is the slice (brief in
`prompts/image_schema_view_brief.md`), and `ImageSchemaQueries(stereotype=...)` asks it:
`schemas(schema_type=)`, `schemas_at(phase=)`, `containments_of(content=)`,
`containments_in(container=)`, `paths_of(theme=)`, `places_in_order(path=)`, and
`changes()`, which joins it with the phase view: for each event, the schemas that stop and
start to hold there.

| Tool | Takes | Answers |
| --- | --- | --- |
| `list_image_schemas` | an action | each schema: its kind, the things it relates by the part each plays, the places of a path in order, and its phases |
| `list_image_schema_changes` | an action | each event at which a schema begins or ends to hold, with what ends and what begins |

### The causal view

`causal-mechanisms.ttl` describes how an action brings about what follows from it. A
`CausalModel` holds `CausalLink`s, each from a cause (`antecedent`) to an effect
(`consequent`) through a `MechanismSpecification`, with its enabling conditions, the
phases it applies during and the links following it in a chain; and
`SuppressionSpecification`s, each naming a link whose effect is unwanted and the
intervention keeping it from coming about. Three shapes hold a model together: cause and
effect are different conditions, no chain leads back to where it started, and what a model
suppresses is one of its own links.

`DescriptionViews.causal_model` is the slice (brief in `prompts/causal_view_brief.md`), and
`CausalQueries(stereotype=...)` asks it: `links()`, `links_during(phase=)`,
`chain_from(link=)`, `starting_links()`, `cause_quantities(link=)`, `suppressions()`, and
`links_bringing_about(effect=)`, which finds the links whose effect says the same as a
given condition and so joins the causal view with the events of the phase view.

| Tool | Takes | Answers |
| --- | --- | --- |
| `list_causal_links` | an action | each link: effect, cause, mechanism with its assumptions, enabling conditions, phases, what it leads on to, and the quantities it depends on, each with the field of the executed action that sets it |
| `list_event_causes` | an action | per event a phase ends at: the condition holding once it happened and the links bringing it about |
| `list_suppressed_effects` | an action | each unwanted effect with its cause, what is done against it and what that is meant to lead to |

### The goals and objectives

`conditions-outcomes.ttl` describes what an action is for and what it is judged by: a
`GoalSpecification`, a `PreconditionSpecification`, a `SuccessCriterion` and a
`FailureCriterion`, each a condition; `OutcomeSpecification`s, each with the condition
holding before and the one holding after; and `ConstraintSpecification`s holding while the
action is carried out. `objectives-tradeoffs.ttl` describes what it is to do well at the
expense of what: an `ObjectiveSet` with an aggregation policy, its `ObjectiveTerm`s (a
quantity, a direction, a weight or a rank) and its hard constraints, which are never
traded off. A term names the terms it `tradesOffAgainst`; the property is symmetric, so
stating it of one term states it of the other. Three shapes hold a set together: the terms
of a lexicographic set each have a rank and no two the same, no quantity is both minimised
and maximised, and no term trades off against itself.

`DescriptionViews.goals_and_objectives` is the slice (brief in
`prompts/goal_view_brief.md`). An action has one goal, one precondition, one criterion of
success, one of failure and one objective set, so a statement giving one of those fields
more than one fragment is refused. `GoalQueries(stereotype=...)` asks the view:
`objective_set()`, `terms_by_precedence()`, `terms_optimising(quantity=)` and
`judged_quantities(conditions=)`, the quantities the given conditions compare.

| Tool | Takes | Answers |
| --- | --- | --- |
| `describe_action_goal` | an action | the goal, the precondition, the criteria of success and failure, the outcomes with what holds before and after, the constraints, and the quantities success and failure are judged by, each with the origin its value is required to come from |
| `list_action_objectives` | an action | the aggregation policy, the terms in their order of precedence, each with its direction, quantity, rank and what it trades off against, and the hard constraints |

### Failure and recovery

`failure-diagnosis.ttl` describes how an action can go wrong. A `FailureProfile` holds
`FailureSpecification`s, each a way of failing with its kind, the condition it is
recognised by and the phases it may occur during (`mayOccurDuring`);
`DiagnosticHypothesis`es, each proposing a condition as the cause of a failure and naming
its rivals (`alternativeTo`, symmetric); and `RecoveryOption`s, each a response to a
failure with the condition it may be tried on, the condition it is meant to bring back,
the ability it needs, the quantity saying how often it may be tried, and the recovery
transition of the phase structure the action goes on by (`resumesThrough`). Three shapes
hold a profile together: its hypotheses and recoveries are about its own failures only,
rival hypotheses explain a failure in common and none is its own rival, and a recovery
resumes out of a phase its failure may occur during.

`DescriptionViews.failure_and_recovery` is the slice (brief in
`prompts/failure_view_brief.md`). Evidence for or against a hypothesis and the strategy
carrying out a recovery are left out: the first is observed, not stereotype, and the
second belongs to the capabilities, which are no view yet. `FailureQueries(stereotype=...)`
asks the view: `failures()`, `failures_of_kind(failure_kind=)`,
`failures_occurring_during(phase=)`, `failures_without_recovery()`,
`hypotheses_explaining(failure=)`, `recoveries()`, `recoveries_addressing(failure=)` and
`control_points_triggering(recovery=)`, the control points of the phase view whose
mismatch leads to the transition a recovery resumes through. `CausalQueries` gained
`links_caused_by(cause=)`, which joins a proposed cause with the causal links starting
from a condition saying the same.

| Tool | Takes | Answers |
| --- | --- | --- |
| `list_action_failures` | an action | each failure: kind, label, what it is recognised by, its phases, its proposed causes with their rivals and the effects the causal view says follow from them, and its recoveries; and the failures nothing is done about |
| `list_failure_recoveries` | an action | each recovery: the failures it addresses, when it is tried, what it brings back, what it needs, its retry budget, the phase it leaves and the phase the action goes on with, and the control points where the need for it is noticed; and the failures nothing is done about |

Both tools have the phase view and the causal view written first, since a failure refers
to phases and transitions and a proposed cause is joined with the causal links.

### The physical and dynamical model

`physical-models.ttl` and `dynamics-control.ttl` describe the action as a physical system
that changes over time. A `PhysicalPropertySpecification` says which property of which
thing gives a quantity of the action its value. A `DynamicalModelSpecification` holds
`ModelVariable`s, each written by a symbol and standing for a quantity; a
`VariableAssignment` per variable giving it a role (state, input, output, disturbance or
constant); and `ModelEquation`s, each with its text, the variable it determines
(`determinesVariable`) and the variables it uses. An equation is listed as an evolution
equation (how a state changes over time), an output equation or an algebraic equation
(one quantity from others at one time); all three are sub-properties of `hasEquation`, so
`has_equation` holds every equation of the model. The model also states what it assumes,
where it applies and which mechanisms of the causal view it represents.

A variable may stand for no quantity: that is something the model needs and the action
does not name, such as the liquid left in the source. Eight shapes hold a model together:
symbols are unique; equations are about the model's own variables; a variable is
determined by at most one equation; a role is given to the model's own variables and to
each at most once; positions within a role are distinct; an evolution equation determines
a state and an output equation an output; an input and a disturbance are determined by no
equation; and only an evolution equation uses the variable it determines.

`DescriptionViews.dynamical_model` is the slice (brief in
`prompts/dynamical_model_view_brief.md`). `DynamicalModelQueries(stereotype=...)` asks it:
`model()`, `assignment(model_variable=)`, `variables_in_role(role=)`,
`variables_standing_for(quantity=)`, `variables_without_quantity()`,
`equation_determining(model_variable=)`, `direct_inputs(model_variable=)`,
`indirect_inputs(model_variable=)`, `variables_following_from(model_variable=)`,
`independent_variables()`, `properties()` and `properties_giving(parameter=)`. What a
quantity follows from is thus read off the equations.

| Tool | Takes | Answers |
| --- | --- | --- |
| `describe_dynamical_model` | an action | the variables of each role, each with its quantity and the field of the executed action that sets it; what the model assumes, where it applies, the causal mechanisms it represents, and the variables standing for no quantity |
| `list_model_equations` | an action | each equation: text, kind (change, output, algebraic), the variable it determines and those it uses; and the variables no equation determines |
| `list_quantity_dependencies` | an action and a quantity | per variable standing for the quantity: its role, the equation giving it, what it follows from directly and through others, and what follows from it |
| `list_physical_properties` | an action | each property: its kind, the thing it is a property of, the quantity it gives its value, and where that value has to come from |

The tools have the causal view written first, since a model names the mechanisms it
represents. Which quantity follows from which is no statement of its own: it is read off
the equations, so every dependency comes with the equation stating how.

### The frame

`frame-perspective.ttl` describes an action as a frame after Minsky (1974): a stereotype
with slots. A `FrameDefinition` holds `SlotDefinition`s, each with a key, the role
(`standsForRole`) or the quantity (`standsForParameter`) of the action it stands for, the
fewest and the most fillers it takes, and what is assumed for it when nothing is said
(`defaultEntity`, a kind of thing); and the conditions the fillers have to meet together
(`fillerCondition`). Three shapes hold a frame together: no two slots have the same key or
stand for the same role or quantity, a slot stands for a role or a quantity and never
both, and a slot's maximum count is not below its minimum.

The ontologies already say which kind of thing may fill a role; the frame adds the
stereotype: what typically fills it. Parent frames and overrides stay in the ontology and
out of this view, as do plain-value defaults, which would be guessed numbers.

`DescriptionViews.frame` is the slice (brief in `prompts/frame_view_brief.md`).
`FrameQueries(stereotype=...)` asks it: `frame()`,
`slots_standing_for_role(role_specification=)`, `slots_standing_for_quantity(quantity=)`,
`required_slots()` and `slots_with_default()`.

| Tool | Takes | Answers |
| --- | --- | --- |
| `describe_action_frame` | an action | each slot: its key, the role or quantity it stands for, whether it has to be filled, the most fillers it takes, the kinds of thing assumed for it, and for a quantity where its value has to come from and the field that sets it; the conditions the fillers have to meet together; and the slots a request may leave unsaid |

### Rules across the views

Every view states conditions in the same classes, so a rule on conditions holds in all of
them. `co:ComparedQuantitiesOfOneKindShape` requires the two quantities of a comparison to
be of one kind of quantity, read from the unit each quantity is given in: a force is not
compared with a torque. A rule added after a view was written does not undo the view: the
part breaking it stays kept and is named by `list_open_description_parts`.

Views are joined on what a condition says, not on how it is worded.
`ConditionMeaning().says_the_same(first=, second=)` holds for one fragment referred to
twice and for two fragments stating expressions that say the same: the same relation of
the same things, or the same comparison, whatever class the condition has, whatever order
its combined parts were stated in, and from whichever side a comparison is written
(`a < b` and `b > a`). `CausalQueries.links_bringing_about` and `links_caused_by` join by
it. No logical equivalence beyond that is worked out. A condition is also worded with its
combined parts in one order, so two tools word one condition alike.

`diagnostic-causal-bridge.ttl` ties a diagnosis to the causal view. A failure profile
holds `DiagnosticCausalAssociation`s (`hasCausalAssociation`), each saying that a causal
link explains a hypothesis and where that applies. Two shapes hold them: the cause
condition is the very condition both the hypothesis and the link have as their cause, and
the hypothesis is one of the profile. A model states an association in the failure view;
`FailureQueries.associations_explaining(hypothesis=)` finds them, and
`list_action_failures` gives them under `explained_by` with the link, its mechanism and
where the explanation applies.

Views are also compared on when things hold. The phase view gives the order of the
phases and the event each ends at; `ViewAgreement(stereotype=...).disagreements()` compares
what the other views place in those phases with it and returns `ViewDisagreement(kind,
parts, phases)` values. A disagreement is reported and refuses nothing: each view stays a
hypothesis, and the comparison does not say which one is wrong.

| Kind | What is found |
| --- | --- |
| `cause_not_yet_holding` | a causal link is placed in a phase whose own ending event, or a later one, first brings its cause about |
| `effect_outside_its_event_phase` | a causal link brings about the event a phase ends at, yet is placed in other phases only |
| `chain_against_phase_order` | a causal link said to lead on to another is placed entirely after it |
| `failure_without_cause_in_phase` | a failure may occur in phases where no causal link brings about what it is recognised by, though one does elsewhere |
| `contradiction_within_phase` | two conditions said to hold on entering or throughout one phase deny each other |

Two conditions deny each other when one is the negation of the other or they are a
comparison and its complement (`ConditionMeaning().contradict`). Only what can be compared
by structure is found; no knowledge of physics is used. `list_view_disagreements` gives
the disagreements of a kept description to the sub-agent, asking no model.

### Answers from every view at once

Three tools join the views on one part of the action, each built from the entries the
views' own tools give, so one thing is stated the same way wherever it is read.

| Tool | Takes | Answers |
| --- | --- | --- |
| `describe_phase_across_views` | an action and a phase | what the phase view says of the phase, the force dynamics and image schemas holding in it, the causal links applying during it, the failures that may occur in it, the recoveries leaving it, and the disagreements about it |
| `describe_quantity_across_views` | an action and a quantity | where its value has to come from and the field setting it, the frame slot and model variables standing for it, the physical property giving it, the objectives optimising it, the causal links depending on it, the events predicted from it, and every condition comparing it |
| `describe_role_across_views` | an action and a role | the frame slot standing for the role, the force dynamics and image schemas its filler takes part in, the events happening to it, its physical properties, and every condition saying something of it |

Each has the views it joins written where they are not kept. `JoinedQueries(stereotype=...)`
holds the queries no single view owns: `conditions_about_quantity(parameter=)` and
`conditions_about_entity(involved=)`, which give each condition once however many
fragments state it, `links_depending_on(parameter=)` and `disagreements_about(phase=)`.

### Asking for a view twice

A view is a hypothesis of one asking; asking again shows how firm it is.
`ViewAskings(knowledge=..., second_writer=..., second_store=...)` has a view written a
second time, by the same model or another, into the description as it stood just before
the view was first written, and keeps that second asking in a store of its own: the
description everyone reads is not changed. For this, `DescriptionKnowledge` keeps every
written view under a record of its own, so the description before each view stays kept;
where it is not, `AskingBaseNotKept` is raised.

`comparison(action_class_name=, description_slice=)` returns an `AskingComparison`. What
the askings state is compared by content, never by the names or labels a model chose:

- `FragmentContent` reads a fragment as its class and what its fields hold, a given
  fragment by its name, a condition by what it says, and a fragment it refers to one step
  deep, so a difference further away does not make it differ. A fragment stating nothing
  but a label is compared by that label.
- `stated_by_both`, `only_in_first` and `only_in_second` list whole fragments, and
  `agreement` is the share stated by both. This is strict: one differing detail makes a
  fragment, and what refers to it, count as stated by one asking only.
- `statements` is the finer figure: a `SingleStatement` says that some fragment of a class
  holds a value in one field, whichever fragment it is, and `statements.share` is the
  share of those both askings make.

The tool `compare_view_askings` (an action and a view) gives both figures with the parts
only one asking states. A sub-agent is offered it when given `view_askings`.

### Specialising for the kinds a request names

A description is of a kind of action in general. Where a request names the kind of a
thing taking part, such as weissbier for what is poured, the description is specialised:
the description in general stays as it is, and a specialisation holds only what the named
kinds change.

`RequestedKinds(kind_by_role=...)` holds the kind named for a role, by the name of the
role's class: a plain name or the IRI of a class.
`Specialisations(knowledge=..., store=...).current_specialisation(action_class_name=,
kinds=)` gives the description in general with the frame of the narrower action written
into a copy of it. It is kept in a store of its own under a `SpecialisationRecord` naming
the kinds, and written by a model only where none is kept for those kinds.

The narrower frame is a `FrameDefinition` whose `parentFrame` is the frame of the action.
It states a `SlotOverride` for each slot whose assumption changes (other typical fillers
as `replacementEntity`, or `suppressDefault`), slots of its own, and further conditions
on the fillers. The requested kinds are told to the model and kept in the record; the
model does not state them. Three more shapes hold frames together: a frame has slots of
its own or a parent, no frame is its own ancestor, and a frame overrides only slots it
takes over, each at most once. `FrameQueries` gained `narrower_frame()`,
`override_of(frame=, slot=)` and `assumed_fillers(frame=, slot=)`; `frame()` is the frame
with no parent.

The tool `describe_frame_for_kinds` (an action and the kinds by role) gives each slot
with the kind the request names for it, what is assumed for it now and in general, and
whether that changed; the narrower frame's own slots and conditions. A sub-agent is
offered it when given `specialisations`.

Five views are narrowed in the same way: force dynamics, image schemas, the causal model,
the goals and objectives, and failure and recovery.
`SpecialisationViews.view_for_kinds(view=, kinds=)` is the view's own slice asked again
for the kinds: the model states only the parts the kinds add, in the view's own types,
and may state nothing. A part of the description in general that would be wrong for the
narrower action is set aside by a `NarrowingSpecification` (`setsAside`, and
`holdsInstead` for the part taking its place), which the description holds under
`hasNarrowing`; a shape forbids naming one part as both. Every slice now records the
names of the fragments it stated (`SliceRecord.stated_names`), which is how what the
kinds added is told from what was there.
`current_specialisation(..., views=[...])` gives the description holding those views, and
has those of the five narrowed that are among them, each kept under a record of its own.
The tool `list_changes_for_kinds` (an action, the kinds and a view) lists what was added
and what was set aside with what holds instead. The phases and the dynamical model are
not narrowed yet: each is read through one container, so a second one beside it would not
be read.

The goals and objectives hold parts that exist once: the goal, the precondition, the
criteria of success and failure, and the objective set. Where the kinds change one, the
model states it anew and whole, and a narrowing sets aside the one the description held
with the new one holding instead; constraints and outcomes are added and set aside one by
one. Three shapes keep this together: a goal, precondition or criterion nothing holds any
more is set aside (`ac:PartInPlaceShape`), the one the description holds is not
(`ac:HeldPartHoldsShape`), and of the objective sets a description holds all but one are
set aside (`ot:OneSetHoldsShape`). `GoalQueries.constraints()` and `outcomes()` give
those that hold, which the goal tool and the comparison of views read.

The description in general and what the kinds change of it are read as one description
of the narrower action. `NarrowedReading(vocabulary=...).narrowed(kept=...)` gives a
specialised description without the parts that do not hold for the narrower action:
those a narrowing sets aside, what only they hold (the mechanism of a link set aside),
and what is about one of them (a suppression of that link, which refers to it through a
field taking one value). A description setting nothing aside reads as it is.

The tools reading a view the kinds can change take the kinds as a further, optional
input `kinds`: the eleven tools of the five narrowed views and the three answering across
views. With it a tool answers from the narrowed reading; without it, of the action in
general as before. `DescriptionViewTool` does this for every tool building on it, given
`specialisations`; a tool given none answers kinds with `KindsNotAnswered`.
`Specialisations.general_views` (every view by default) is what the description in
general holds before it is specialised, so that every tool reads one and the same
specialisation for given kinds.

What the kinds change of a view can be asked for twice like a view itself.
`KindsAskings` (a `ViewAskings` with `specialisations` and `kinds`) has the change written
once more into the specialisation as it stood before, keeps it beside the first, and
compares the two; a change stating nothing is an asking like any other, so a view the
kinds are said to change nothing of is firmer when a second asking says so too. The tool
`compare_view_askings` does this when a call names `kinds`. Each change
`list_changes_for_kinds` lists carries the grade of the specialisation.

A model states a view by calling its tool once in a turn. A turn holding several calls is
refused whole (`SeveralStatementsInOneTurn`) and none of them is judged, so nothing of a
refused turn stays in the description.

`DescriptionToolCatalogue(knowledge=..., specialisations=...)` gathers the tools of every
view and `list_open_description_parts`; `DescriptionViewTool` is what the tools of a view
build on: it names the views it answers from and has those written that are not kept.
The tools of one view are listed by a `ViewToolCatalogue`, which names their classes.

### The comprehensive designator

`ComprehensiveDesignators(specialisations=...).designator(action_class_name=, kinds=None)`
gives the whole description of an action as one object, a `ComprehensiveDesignator`: every
view the specialisations' `general_views` name and, where kinds are given, what they change
of each, read as one for the narrower action. A model writes only what is not kept.

Its `parts` hold every fragment that holds for the action as a `DesignatorPart`: the
fragment, the name the description refers to it by, the view it was stated in, the model
that stated it, whether it holds only for the kinds, and its grade. What the ontologies
state of the action (its roles, quantities and kinds of phase) has no view and is graded
`Defined`; what a model stated is graded `Generated`. `parts_of_view(view_name=)`,
`parts_added_by_kinds()` and `parts_graded(grade=)` are EQL queries over the parts, and
the queries of every view are asked of `designator.stereotype`. A kept slice that does
not record the names of what it stated raises `PartWithoutOrigin`.

A designator also says what is not settled of it: `open_parts` (what the ontologies
require and it does not state), `broken_rules`, `disagreements` between its views, and
`asking_comparisons` for every view, and every change the kinds make, that a second
asking is kept of. Given `view_askings`, `ComprehensiveDesignators` reads those second
askings and asks no model for one (`ViewAskings.kept_comparison` gives ``None`` where
none is kept). Each part then says whether it was `stated_twice`: `True` where the second
asking states the same, `False` where it does not, ``None`` where its view was asked once;
`parts_stated_only_once()` gives the weaker hypotheses among those asked for twice.

A designator ties what it says to the executed action. Its `fields` hold one
`DesignatorField` per field the profile ties to a role or a quantity: the field's name on
the Python class, how it is tied, the kind the request names for its role, what the frame
of the action asked about assumes for that role, the conditions of any view about what
fills it or about its quantity, the causal links depending on its quantity, and the
variables of the dynamical model that follow from it. `fields_given_a_kind()` and
`fields_tied_by(tie=)` are queries over them; `field_names_left_out` names the fields the
profile says the description is silent on. A role or quantity the profile ties to no
field, such as what is poured, has no entry.

The sub-agent gives a designator through the tool `describe_action_designator` (an
action and, optionally, the kinds by role), offered when it is given `specialisations`.
The tool answers with an overview: how many parts are backed in each way, the views with
who stated them, what the kinds add and set aside, the fields of the executed action with
what bears on each, the fields left out, and under `not_settled` what is open, broken,
disagreed on and stated only once. The content of a view is still read with the view's own
tool. The tool keeps every designator it gave, and the sub-agent hands those of its
conversation on as `carried_knowledge()`.

The orchestrator is told to ask for the designator early, naming the kinds the request
names, and to say which of it its choices rest on. A slot value is still a finding of a
sub-agent: the designator never gives one. Each resolved query is recorded in
`Orchestrator.resolutions` as a `QueryResolution`: the request, the values given to the
open slots, the orchestrator's explanation, and what its sub-agents carried along, which
for the general knowledge is the designators it gave.

## Planning an activity

The planner sits above the orchestrator. It turns a task in words, such as setting the
table for two, into the steps a robot carries out in one home, each step an action the
orchestrator then resolves. Like the views of an action, every part of the plan is written
by a language model and checked before the next part is asked for; what the models state
stays a hypothesis, and the home is only read.

```python
from llm_reasoner.belief_state.believed_home import BelievedHome
from llm_reasoner.planner.activity_planner import ActivityPlanner

planned = ActivityPlanner(
    vocabulary=vocabulary,
    instruction_writer=instruction_writer,
    instruction_store=instruction_store,
    view_writer=view_writer,
    account_writer=account_writer,
).plan(task="set the table for two", home=BelievedHome(belief_state=belief_state))
```

`ActivityPlanner.plan` gives a `PlannedActivity`, built in this order:

| Part | Module | What is written or computed |
|---|---|---|
| Instructions | `planner/instructions.py`, `planner/instruction_store.py` | Steps a person would follow in any home, kept on disk |
| The activity in general | `planner/activity.py`, `planner/activity_views.py` | What the activity needs (a frame per set of things) and how its things are arranged |
| The activity in the home | `planner/home_kinds.py` | A copy of the general description with what the home changes, naming only kinds the home holds |
| How far it is done | `planner/goal_check.py`, `planner/home_frames.py`, `planner/frame_laying.py`, `planner/frame_checks.py` | Which slots a thing of the home fills so that the stated conditions hold |
| The steps | `planner/steps_view.py` | One step per needed thing still to bring, in an order that respects what locates what |
| The account | `planner/step_account.py` | Which step carries out which instruction, and why an instruction is dropped |

The planner asks the home only through `HomeToCheck` (`planner/home_to_check.py`): the
kinds it holds, its things of a kind, and whether a relation holds of given things.
`BelievedHome` answers it from the belief state. `DraftPlan` (`planner/draft_plan.py`)
orders the steps of the home's copy that still have a slot to fill. Carrying the steps out
is not connected yet.

## Parts not connected yet

The package also holds the parts that resolved a query in one model call: the prompt
builder, the answer decoder, the naming of candidates by token, and the client interface of
a single completion. The orchestrator uses a few pieces of them (the keys of a slot's entry,
how a default is written, the rejections of a slot, the reading of plain values); nothing
calls the rest for now. The backend that used them is kept in
[`doc/archive/direct_resolution`](doc/archive/direct_resolution).
