# The image schema system (third draft)

It says what an everyday event is made of in space: which **image schemas** hold in each of its scenes, such as containment, support and source-path-goal, between whom, and what
each of them requires. It is a draft. It needs none of the other systems. It can watch a plan
of Coraplex, and the coordinator asks it for the scenes of an action and has it follow them.

It is built, asked and queried like the other systems, from [the common core](shared.md), which has to be installed too. It needs none of the others,
and changes nothing in CRAM. It only gives advice: whoever carries out an action decides.

Milk is taken out of the fridge, the example of Hedblom et al. 2021, as Claude Sonnet 5.6 described it (`python demos/image_schemas/fetch_milk.py`):

| Scene | begins | ends |
|---|---|---|
| 1 the hand reaches for the door | at the start: `Containment(milk, carton)`, `Containment(carton, fridge)`, `Support(carton, fridge)`, `Covering(door, fridge)` | |
| 2 it grips the door | `Link(door, hand)` | |
| 3 it pulls the door open | `Opening(fridge)` | `Covering(door, fridge)` |
| 4 it lets go and reaches in | | `Link(door, hand)` |
| 5 it grips the carton | `Link(carton, hand)` | |
| 6 it lifts the carton | so `Support(carton, hand)` | `Support(carton, fridge)` |
| 7 it takes the carton out | | `Containment(carton, fridge)`, and so `Containment(milk, fridge)` |
| 8 it sets it on the table | `Support(carton, table)` | |
| 9 it lets go | | `Link(carton, hand)` |
| 10 to 12 it pushes the door shut and leaves it | `Compulsion(door, hand)`, `Covering(door, fridge)` | `Opening(fridge)`, `Compulsion(door, hand)` |

## Asking

```python
from krrood.entity_query_language.factories import entity, not_, set_of, variable
from semantic_digital_twin.reasoning.predicates import SupportedBy
from kr_systems.knowledge_systems.image_schemas import *

system = ImageSchemas()
fetching = system.imagine("take the milk out of the closed fridge and put it on the table", carton=carton.root, table=table.root)

movement, needed = variable(SourcePathGoal, fetching.schemas), variable(ImageSchema, fetching.schemas)
set_of(movement, needed).where(                       # what has to be so for something to come out of the fridge?
    GoesOutOf(movement=movement, container="fridge"), Requires(schema=movement, needed=needed))

support = variable(Support, fetching.schemas)         # CRAM's own predicates work in the same query
entity(support).where(SupportedBy(supported=support.supported, supporting=table.root))

one, other = variable(Event, system.events), variable(Event, system.events)
set_of(one, other).where(ResemblesEvent(event=one, other=other), one.name != other.name)    # letter into envelope, apple into bowl
```

| of | predicates |
|---|---|
| a schema and a scene | `HoldsIn`, `BeginsIn`, `EndsIn` |
| two schemas | `Requires(schema, needed)` |
| a movement | `GoesInto(movement, container)`, `GoesOutOf`, `IsFalling` |
| a schema | `IsImplied`, `TakesPartIn(thing, schema)` |
| two events | `ResemblesEvent(event, other)`. `counterparts(one, other)` says who takes the place of whom |
| anything | `IsHypothesis`, `StandingOf`, `SaidBy`, the same in all systems |

What is asked about two things is a `Triple` of KRROOD, as `SupportedBy` is in CRAM. A participant is whatever the caller gave for it, such as a `Body`, and else its name.

Eleven actions can also be asked for by name, as the other systems or CRAM call them. Their roles are always the same, whatever plays them:

```python
system.imagine("PickUpAction", hand=robot_hand, object=carton, support=table)      # the same as "PickingUp"
```

These are `Navigating`, `PickingUp`, `Placing`, `MovingAndPickingUp`, `MovingAndPlacing`, `PickingAndPlacing`, `Pouring`, `Carrying`, `Transporting`, `Opening` and `Closing`, in `actions.json`. Only the question is written there. The scenes are a model's, as for
any event. The class of any other action of Coraplex can be given instead of a name. Its description is then the question.

An event in plain words can have other names for its participants than the first one who asked used. Then a model describes it once more with these, which costs another question, and both are kept.

For an event that nobody has described yet, a model is asked inside of `with system.asking(Claude(client=anthropic.Anthropic())):`, as in the other systems.

## What is laid down, and what a model says

| | from |
|---|---|
| Which image schemas there are, their two roles, and what each means | the literature, in `schemas.py` |
| Twelve laws, such as "what is in a container goes where the container goes" | nine from the literature, two ours, and one read from the scenes of the 2019 paper. Each has a `source` |
| Which events there are, who takes part, which scenes they have, and which schemas begin and end in each | **a language model**, so it is a hypothesis for good |
| What goes along, what is in something by way of something else, what requires what, whether something falls | follows from what the model said, by the laws. `follows_from` names the law for the first two |

No event is written in the code. `library.json` holds 27 answers: 23 of Sonnet 5.6, unchanged and of 27 December 2026, and those for navigating, for
moving and picking up or placing, and for picking and placing, which Claude Opus 5.6 wrote while it repaired the system.

| Schema | Participants | from | is in CRAM as |
|---|---|---|---|
| `Containment` | contained, container | Johnson 1987 | `InsideOf` |
| `Contact` | | Hedblom et al. 2019 | `InContactWith` |
| `Support`, which is a `Contact` | supported, supporting | Hedblom et al. 2019 | `SupportedBy` |
| `Link`, which is a `Contact` | | Hedblom et al. 2021 | `GripperHolds`, for a robot's hand |
| `PartWhole`. It ends when something is cut or broken | part, whole | Johnson 1987 | `parts` of an annotation |
| `Opening` | container | Mandler and Pagán Cánovas 2014 (OPEN) | how far the doors, or the drawer, have moved |
| `Above`, for VERTICALITY | | Pomarlan et al. 2023 | `Above`, and over it, and not touching |
| `Blockage` | blocked, barrier | Johnson 1987 | |
| `Compulsion`, which is a `Contact` | pushed, pushing | Johnson 1987, Hedblom 2023 | |
| `Covering` | cover, covered | Lakoff 1987 | a closed door. Of other covers nothing |
| `Tilted` | tilted | Pomarlan et al. 2023 | leans more than `SupportedBy` allows |
| `SourcePathGoal`, with a `way`: along a path, over and over, or turning | mover, start, goal | Johnson 1987, Hedblom 2017 | moves by more than the tolerance of `SupportedBy` |

Left out: CENTRE-PERIPHERY, SCALE, BALANCE and ATTRACTION. GOING_IN, GOING_OUT and falling are merges of a movement with
other schemas in the papers, so they follow from the scenes and are not asked for.

**What is checked.** An answer is played through from the first scene to the last. Nothing may end that was not so, come together without a movement, move without a cause, go in or
out without an opening, or hang in the air at the end. Nothing is both covered and open, and a place is never what is blocked. If something is wrong the model is told and asked again, at most three times in all, and then refused.

## The papers


* Johnson 1987, *The Body in the Mind*: the idea, and most of the schemas. Not read for this; taken from what the others say of it.
* [Mandler and Pagán Cánovas 2014](https://pages.ucsd.edu/~jmandler/abstract/MandlerPaganC.pdf), *On defining image schemas*: the smaller building blocks.
* [Hedblom, Kutz, Peñaloza and Guizzardi 2019](https://rpenalozan.github.io/papers/HKPG-KI19.pdf), *Image Schema Combinations and Complex Events*: a new scene begins when a schema does.
* [Hedblom, Pomarlan, Porzel, Malaka and Beetz 2021](https://ceur-ws.org/Vol-2969/paper33-CAOS.pdf), *Dynamic Action Selection Using Image Schema-Based Reasoning for Robots*.
* [Pomarlan, Dhanabalachandran and Beetz 2023](https://ceur-ws.org/Vol-3511/paper_08.pdf), *Towards Reactive Robotics with a Pinch of Image-Schematic Reasoning*: roles, requires, enables.
  Its [rules](https://github.com/mpomarlan/silkie) for a pouring task are open. None of that code is used here.

Ours are: asking a language model at all, the exact form of a scene, the checks, how `requires` is worked out, and when two events count as alike. The papers define the schemas in logic
over regions and movements. That is not done here: CRAM's predicates say whether something holds.

## With a world

`knowledge_systems/image_schemas/digital_twin` asks the [world agent](world_agent.md) for all of this, as the table in `looking.py` says, so every system gets the same answer. It changes nothing there.
`WorldLooks(world=...)` takes whom to ask. Without that it is the world agent for the world that the participants are in.

```python
from kr_systems.knowledge_systems.image_schemas.digital_twin import HoldsNow, WorldLooks

scenes_like_now(fetching, WorldLooks())                                      # which scenes could this be?
compare(fetching.scenes[-1], WorldLooks(), source="semantic digital twin")   # what is not so, kept as evidence

set_of(movement, needed).where(                                              # what is still missing for the carton to come out?
    GoesOutOf(movement=movement, container=fridge), movement.mover == carton, Requires(schema=movement, needed=needed), HoldsNow(schema=needed) == False)
```

In CRAM's kitchen with a PR2, the last query answers what is still missing: the open fridge and the grip, and only the grip once the door is open. `scenes_like_now` follows the carton
through the scenes. In `test/test_kitchen.py` the door and the carton are put where they should be, and no robot moves.

The world says nothing (`None`) of `Blockage`, `Compulsion` and what has no body. A door counts as open from half of its way on, as for all systems, and as shut before. A scene counts as like now if nothing speaks against it, so scenes that differ
only in such things are found together. `MovingLooks` also sees movements, and that a hand holds a door because the two move together. It has to be asked again and again, as a watcher does.
Because everything moves then, it evaluates the same questions itself and does not go through the agent.

Use `ImageSchemas` from `digital_twin` for things in a world. It is the same system, but what the SDT says that a thing is comes first: a table for the object of `PickUpAction`, or a
fridge for the hand, is refused with `CannotTakePart`. Bodies without an annotation and plain words are taken as they are. A thing may be given as its annotation or its body, a hand also as
its arm or robot, and a table also as its `supporting_surface`.

A vessel is above another one if its middle or the lip that it pours over is, since Coraplex tips it beside the rim. `Milk` has the same body as its carton, so that it has left the carton
is seen by the fill levels. Whoever looks once sees whether the carton is empty. `MovingLooks` compares with the beginning, so it also sees when a part is poured, or into a mug that is not empty.
Without a measured level nothing is said of it. `PouringAction` of Coraplex ends with the vessel tipped. The scenes in which it is turned upright again come only with `TurnUprightAfterPouring` (`careful_execution/turn_upright_after_pouring.py`), which the coordinator always adds.

`opening_ratio` of CRAM is 1.0 for the right cupboard door of that kitchen while it is closed, because that door turns the other way. So the world agent works out the share from the
position where the door is mounted (`OpeningOf`).

## With a running plan

`SceneWatcher` goes along with a plan of Coraplex and says at every tick which scene the world could be in. It only watches, and none of the other systems is needed.

```python
from kr_systems.knowledge_systems.image_schemas.digital_twin.watching import SceneWatcher

watcher = SceneWatcher(event=system.imagine("TransportAction", hand=arm.end_effector, object=mug, support=island, other_support=table))
executor.extensions.append(watcher)          # before executor.execute()
watcher.following.now, watcher.following.surprises      # the scenes it could be in, and when it looked like none of them
watcher.finish(executor)                     # what should be so at the end and is not
```

`demos/image_schemas/follow_a_plan.py` was run with a PR2 in CRAM's apartment, in Coraplex's simulation without physics.

| plan | what was seen | Coraplex says |
|---|---|---|
| a mug from the island to the table | scenes 1, 2, 3, 4, 5 in the order that the model said, and nothing missing at the end | succeeded |
| the same, but told to let go 24 cm above the table | scenes 1, 2, 3, and then none of them from the moment the hand let go. Missing: `Support(mug, table)` | succeeded |
| a drawer is opened | scenes 1, 2, 3, 4, told apart by what moves. At the end it is open | succeeded |

* The scene in which the mug is gripped and still stands lasts one tick of 0.05 s, since the simulation attaches it and lifts at once. So every tick is looked at.
* A movement can pause, so it never rules a scene out. It only says which one is likelier.

A scene only counts as seen, and only then gets evidence, if at some moment the world could be in no other and everything that is different in it from the beginning
could be seen. All others that may have come are in `watcher.following.undecided`. `watcher.following.untold` has what should be so at the end and nobody could see, so
that "nothing is missing" is not taken for more than it is.

`watcher.following.expected` says what has to stay so, what should begin or end next, and what is missing already.

`Following` does the same for any world: it only needs a function that says whether a schema holds.

## Learning from what happened

```python
system = ImageSchemas(learned="learned.json", seen="seen.json")
system.remember(watcher.following)           # evidence for or against every scene, from now on
with system.asking(model):
    system.reconsider("Transporting")        # is the description wrong, or did the run go wrong?
```

If a model describes the event in the same way again, what was seen still counts. If it changes the description, evidence starts anew, and a run that began before is not kept. Nothing
becomes a fact.

What was seen counts as simulated unless whoever follows says `is_simulation=False`. The coordinator takes that from its source. A run that does not end as described went wrong and says
little about how the event goes, so it only counts as long as not more runs ended as described. `runs_of` still has it. After something was picked up, the hand may go on with it: that it is
no longer above what it stood on is not missing then.

Several programs can share these files. An entry that cannot be used hides no others, and `system.unusable` says why it is left out.

## How well a model does it

`api-test/expected.json` has 12 household events with what should be different at the end, written down by Claude before they were asked, so it is no independent test. Of 48 answers of
Haiku 5.5 with this draft, 47 were counted right and 37 were so at the first attempt. The one counted wrong was right, but used another name for a plug. Only the change from the first to
the last scene was judged, and not whether every scene in between is true.

## Limits

* Two answers can cut the same event into different scenes. Whoever builds on it should look for a schema and not for the number of a scene.
* Whether an event is refused is decided strictly. The papers let their rules have exceptions.
* A carton, a bottle without a known cap and other vessels that CRAM does not call open say nothing about being open.
* Two events are alike only if they end in just the same change. A letter from a table and one from a drawer are not alike. What happens in between is not compared.
* `Containment`, `Support` and `Blockage` are also classes of the property system, where they say what a thing *could* do. Do not import both with `*`.

## Run it

```bash
pytest test/kr_systems_test/test_knowledge_systems/test_image_schemas
python demos/image_schemas/fetch_milk.py            # needs neither a robot nor a key
python demos/image_schemas/follow_a_plan.py table   # or air, or drawer. A simulated PR2, about a minute, no key
```
