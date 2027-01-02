# The Flanagan system

It says which **motion phases** an action has. Each phase has what it needs before it can start, a motion, forces, a subgoal, the event that ends it, how that event will be
sensed, and what it means if it does not come. The subgoal of one phase is what a later one needs, so an action is a chain that can be asked about.

It follows [Flanagan, Bowman and Johansson 2006, Control strategies in object manipulation tasks](https://robots-that-learn.github.io/resources/FlanaganBowmanJohansson06.pdf),
and [Johansson and Flanagan 2009](https://web.stanford.edu/class/cs114/readings/MK-Johansson.pdf) where that says more. It needs neither the frame generator nor the
property system. It only gives advice: whoever carries out an action decides.

Lifting a mug, as the model described it:

| | |
|---|---|
| needs | the hand grips firmly enough to lift without slip, the hand holds the mug, the mug rests on the table |
| motion | the hand pulls up until the thing comes free |
| forces | the load rises, the grip follows the load |
| subgoal | the mug does not touch the table |
| ends when | the mug leaves the table (`LiftOff`). The load reaches the weight |
| signals | touch: the load stops building and the thing moves freely |
| if it does not come | the thing is heavier than thought or stuck: pull and grip harder in small steps. The weight was believed wrongly |

## Asking

```python
from krrood.entity_query_language.factories import entity, not_, set_of, variable, variable_from
from semantic_digital_twin.reasoning.predicates import SupportedBy
from kr_systems.knowledge_systems.sensorimotor import *
from kr_systems.knowledge_systems.sensorimotor.digital_twin import SensorimotorSystem   # the same, and it looks at the digital twin

system = SensorimotorSystem()
placing = system.expect("Placing", object=mug, support=table, hand=arm)
compare(placing, observed)                       # what really happened so far, for example from segmind

phase = variable(Phase, placing.phases)          # which phase cannot start yet, and why?
needed = variable_from(phase.preconditions)
set_of(phase, needed).where(not_(HasBegun(phase=phase)), not_(Holds(condition=needed)))

event = variable(SurfaceContact, placing.events) # CRAM's own predicates work in the same query
entity(event).where(IsMissing(event=event), not_(SupportedBy(supported=event.tracked_object, supporting=table.root)))

said = variable(Statement, system.stored)        # what was only said by a model, and what observations say to it
entity(said).where(IsHypothesis(statement=said), StandingOf(statement=said) == Standing.DISAGREED)
```

**With a world, what the digital twin says comes first.** A thing can be given as its annotation or its body, and a hand as the arm. Whoever cannot play a part is refused with
`CannotTakePart`: a table is no hand, and no hand holds furniture, a floor or a wall, unless CRAM says that it can be grasped or moves on a joint. The kind comes from the
annotation, and the mass, the friction and the fill level of the object from the world. Nothing is refused or looked up where the digital twin says nothing.

A part that nobody is named for can be played by anything that plays no other part, so a hand is never taken for the table. Whoever names the support also learns of a thing that
was put on the wrong one. `compare(action, None)` says that nobody looked, and `watched=[...]` at what somebody did: then an event is "nobody said", and not "missing".

`needed.brought_about_by` is the phase that should have brought it about, or None if it has to be so before the action (`placing.needed_before`). So the reason can be
followed back. `python examples/which_phase_waits.py` shows it without a robot. After the mug was let go in the air:

```
Unload cannot start yet: it needs that mug touches table, which Transport brings about (disagreed)
Unload cannot start yet: it needs that hand holds mug
```

| of | predicates |
|---|---|
| a phase | `IsReadyToStart`, `HasBegun`, `IsOver`, `Prepares(phase, later)`, `IsHeldDuring(thing, phase)` |
| a condition | `Holds`, which a supposition does as well, and `WasChecked` |
| an event | `MakesContact`, `IsFelt`, `IsSeen`, `IsHeard`, `HasHappened`, `HappenedAsPredicted`, `WentOtherwise`, `IsMissing`, `DependsOn(event, on)`, and with a value `CorrectionFor`, `PredictedValue`, `PredictedAt` |
| anything | `IsHypothesis`, `StandingOf`, `SaidBy`, the same in all systems |

`not_(HappenedAsPredicted(...))` also gives the events of which nobody said anything. `WentOtherwise` gives only those that something speaks against. A misspelt property is refused with
`NoSuchProperty`.

## Where the knowledge comes from

**No phase of any action is written in the code.** A model says which phases there are and everything in them, also for picking up and placing. What is laid down is

1. the question (`questions.py`): the way in which the papers look at an action, the parts, and what each field means,
2. the form of the answer, a JSON schema. Relations, ways of moving, forces, senses and properties are words from short lists, reasons and advice are free text,
3. what cannot be right (`checks.py`). An answer is played through from the first phase to the last. If something is wrong, the model is told and asked once more, and then refused.

| checked | from |
|---|---|
| every phase needs something that an earlier one brought about, and nothing that is not so then | ours; that the end of one phase is the start of the next is from 2006 |
| the subgoal is so after the event that ends the phase, and was not before | 2006 |
| there are no forces without a contact, and the grip follows the load | 2006 |
| the load reaches the weight when a thing leaves what carried it | 2006 |
| contacts with the hand, or with what it holds, are felt | 2006 |
| nothing leaves what it does not touch, moves without a hand, or hangs in the air at the end | ours |

What passes can still be wrong. It is a **hypothesis** and stays one. `said_by` names the model that said it. The few things that no model said, such as slips, have a `source`
instead: one of the papers, or ours. Observations only change its `standing`: open, agreed, disagreed or mixed. An event that came, but was not noticed by a sense that was predicted, is mixed.
Most of it stays open for ever in the simulation, such as everything about forces.

The system comes with `library.json`, in which Claude Sonnet 5.6 described picking up, placing, pouring and carrying on 27 December 2026. It holds the answers unchanged, so nobody is asked while
a robot acts, and the same question gives the same answer. `system.ask_again("Placing")` has a model describe it anew, and `forget` goes back.

```python
with system.asking(Claude(client=anthropic.Anthropic())) as asked:      # Haiku 5.5 unless told otherwise
    system.expect("hang a towel on a hook")
```

## The phases of the four actions

| Action | Phase | Event that ends it | In the papers |
|---|---|---|---|
| `PickingUp` | Reach | `GraspContact`: the fingers touch the thing | 2006 |
| | Grasp | `GoalStateReached`: they grip firmly enough | no |
| | Lift | `LiftOff`: it leaves what it stood on | 2006 |
| | Raise | `GoalStateReached`: it is at the height at which it is carried | 2009, Box 3 |
| `Placing` | Transport | `SurfaceContact`: it touches the surface | 2006 |
| | Unload | `GoalStateReached`: the surface carries it wholly | the phase in 2009, not this end |
| | Release | `LettingGo`: the fingers leave it | 2006 |
| `Pouring` | Position | `GoalStateReached`: it is above the vessel | no |
| | Tilt | `FlowBegins`: the contents run into it | no |
| | Fill | `GoalStateReached`: enough is in it | no |
| | Straighten | `FlowEnds`: nothing runs any more | no |
| `Carrying` | Transport | `GoalStateReached`: it is at the other place | no |

Nobody is asked about the actions that CRAM joins from others. Their phases are those of their parts, and what one part needs an earlier one can bring about:

| CRAM | here | parts with phases |
|---|---|---|
| `MoveAndPickUpAction` | `MovingAndPickingUp` | `PickingUp`, since driving with an empty hand has none |
| `MoveAndPlaceAction` | `MovingAndPlacing` | `Carrying`, `Placing` |
| `PickAndPlaceAction` | `PickingAndPlacing` | `PickingUp`, `Placing` |
| `TransportAction` | `Transporting` | `PickingUp`, `Carrying`, `Placing` |

In the last two the thing is taken from the `support` and put on the `other_support`. Two phases of the same name have the action in front, such as "Placing: Transport".

The contact events and their order are those of the papers. The question suggests the names Reach, Lift, Transport, Release, Tilt and Straighten for certain events, but not which phases an action has.
"Unload" is the word of the paper of 2009, although the question does not mention it.

**Three kinds of events.** Contacts are the main one. *Goal states* are for a phase at whose end nothing is touched or left. The paper of 2009 has one of them, reaching the goal height. A *slip*
ends no phase, but can disturb each phase in which something is held (`phase.disturbances`). It and its correction are from the paper of 2009, so no model is asked for it. If nobody says whether a goal
state was reached, the event is "nobody said" and not "missing", and the chain goes on.

## What is remembered

```python
system = SensorimotorSystem(remembered="felt.json")
picking_up = system.expect("PickingUp", object=mug.root, kind="Mug", cues={"weight": 0.3}, support=table.root, hand=hand)
picking_up.event_of(LiftOff).beliefs["weight"]        # 0.3, from a cue
compare(picking_up, observed, is_over=True)           # observed[...].measured == {"weight": 0.45} when it left the table
system.learn_from(picking_up)                         # the next prediction for this mug starts from 0.45

known = variable(Remembered, system.memory.entries)
entity(known).where(known.property == "weight", known.value != None, known.value > 0.4)
```

What a prediction starts from, in this order: what the digital twin says of this very thing (the mass that CRAM gives to every body counts as not said), what was felt of this very thing, the average of others of its kind, and a cue that the caller gives,
for example from the property system. A thing that nobody knows anything of has no predicted value.

| what happened | what is remembered |
|---|---|
| a value was measured, and differs by more than 10% | the new value, after one lift |
| it left the table too late or never, and nothing was measured | it weighs more than predicted, and a cue below that is not believed any more |
| the lift never began, the hand never touched it, or it fell out of the hand | nothing of its weight |
| it left too early, and nothing was measured | it weighs less than predicted |
| it slipped | less friction than predicted, if there was a value |
| something was poured | the carton weighs less than before and the mug more, until they are lifted again |

A cue that no thing can have, such as a weight below zero, is refused with `ImpossibleValue`, and what a sensor says of that sort is not learned. If one entry of a file cannot be right, only
that one is left out. `system.memory.unusable` and `system.unusable` name them, and they stay in the file so that somebody can put them right. Two programs can share the files.

How each action went is kept too, with `SensorimotorSystem(seen="seen.json")` and `system.remember(action)`, which the watcher calls. From then on it is evidence for or against the phases
that a model named, so `system.stored` no longer only holds guesses. A run that went wrong does not count once more runs went well, and runs of a real robot and simulated ones are
weighed apart. `compare(..., is_simulation=False)` and `EventWatcher(is_simulation=False)` say that a real robot was watched. Without it everything is taken for a simulation, and what a
simulation felt never takes the place of what a robot felt.

`examples/lift_and_remember.py` has the PR2 lift the same mug three times, each time in a new program that shares only the file. The simulation has no
forces, so **the felt weight is given by hand**. "Too late" in the second lift follows from that weight. The mug itself left the island at the predicted moment.

| lift | predicted | felt | comparison | remembered |
|---|---|---|---|---|
| 1 | nothing | 0.3 kg | as predicted, since there was no value to differ from | 0.3 kg |
| 2 | 0.3 kg | 0.45 kg | too late, heavier than predicted | 0.45 kg |
| 3 | 0.45 kg | 0.45 kg | as predicted | 0.45 kg |

It changes the prediction and the advice, but not yet how Coraplex lifts, because there is no force there to change.

## When it should happen

The papers say that events are predicted in time, and that both an event that comes too soon and one that does not come at the predicted moment set off
the correction. They do not say how to calculate the time, so that part is ours.

Whoever carries out the action tells when the movement begins that is to bring about the event, how long it would take at full speed, and when it is over.

```python
event = placing.event_of(SurfaceContact)
event.movement = Movement(begins=70.0, takes=0.25)     # going down onto the table.  EventWatcher does this for Coraplex
event.predicted                                        # earliest, at, latest
compare(placing, observed, now=70.6)                   # nothing touched yet: missing, although the action still goes on

at = PredictedAt(event=event)                          # with event = variable(SensorimotorEvent, placing.events)
entity(event).where(at != None, at < 70.5)
```

* The first time, the event is only predicted to come during the movement. If the movement is over and nothing came for 0.1 s, it is missing.
* After that it is remembered when in the movement it came, as "pace of Transport", so that a slightly longer or slower movement gets a later time. An odd time
  moves this only half of the way, and not at all if something else was wrong: the surface was not where it was told to be, or the thing was heavier, or less was in it.
* A movement that takes more than 1.25 times as long as the remembered one, or less than 1/1.25, has no moment of its own yet. Part of the time goes with the speed and part does not, so the event is
  predicted from the one to the other, and `predicted.at` is None. The next time at that speed it is known. Files from before version 0.3.0 do not say how long the movements took, so their paces are left out.
* It may be off by 0.1 s, the delay of people in the paper of 2009, and a quarter of the time that it was to take.
* For pouring that depends on how full the carton is. Without that it is only during the tilting. With a cue such as `cues={"fill level": 0.9}`, whoever tilts can
  say when it should run (`../sensorimotor-for-coraplex/fill_to_level.py` does), and then also how full it seems to have been.

`EventWatcher` finds these movements in Coraplex's actions, looks at every tick while an event is due, and puts whatever is not as predicted into
`noticed`, with the time at which it was clear. Tried with the PR2 and a mug, each time in a new program that shares only the file of what is remembered:

| | predicted | what happened |
|---|---|---|
| five carries to three places on the table | a moment for all 20 events | all within 0.15 s, nothing reported |
| 2 cm above the table | contact at 72.05 s | noticed as missing at 72.15 s, 0.15 s before the mug was out of the hand |
| 24 cm above it | contact at 68.60 s | noticed at 68.75 s, 0.20 s before |
| two places beside the table, by mistake | contact | noticed as missing, 0.10 s before |
| set down at 0.05 m/s instead of 0.4 | 74.91 s | 74.35 s, so 0.56 s off, but allowed for a movement that long |
| the same, onto a table 3 cm higher than told | 70.36 s | 69.20 s: too early |
| a table 3 cm higher, at 0.4 m/s | 67.30 s | 67.20 s: not noticed, and then a false "missing" for the opening of the hand, which took 0.2 s longer |

At full speed 3 cm are less than 0.1 s, so a surface that is too high is only noticed when the hand goes down slowly.

## What is whose

| | from |
|---|---|
| Phases that end with contact events, which are the subgoals; grip follows load; compare prediction and reality; one phase starts from the predicted end of the last | 2006, Figure 1 and p. 650 to 654 |
| Reaching a goal height as a subgoal; slips; corrections for too heavy and too light | 2009, Box 3 and p. 347 to 352 |
| Weight, friction and shape are remembered, and one lift is usually enough for a new weight | 2006, p. 651 f. |
| A prediction can come from this thing, its kind or a cue | 2009, p. 351 |
| Events are predicted in time; too early and absent both set off a correction; the 0.1 s | 2006, p. 652; 2009, Figure 2 |
| **Preconditions, the motion in words, and what follows from them: which phase can start, and "before its turn"** | ours |
| Goal states other than the goal height; everything about pouring and carrying | ours, and the model |
| How the time is calculated and learned; the order of thing, kind and cue; the average; the 10%; "more than" and "less than" | ours |
| Everything in a phase of an action | the model that `said_by` names |

What holds before and after a whole action is for the frames. The preconditions here are those of each phase inside of it.

## How it fits with segmind

Both are about contact events, so CRAM's segmind supplies what really happened. Neither its code nor its README names Flanagan.

| | segmind | here |
|---|---|---|
| says | which events happened | which should happen, and what a difference means |
| when | while or after it happens | before |
| from | the geometry of the world | a language model, asked and checked in the way of the papers |
| has | contact, support, grasp, containment, motion, and pick-up and placing made of these | phases with preconditions, motion, forces, subgoals, senses and corrections |

`tracked_object` and `with_object` mean the same in both. `SegmindObserver` translates: `GraspEvent` and `LossOfGraspEvent` are the hand touching and
leaving, `ContactEvent` or `SupportEvent` and their losses are the thing touching and leaving something else. segmind reports a support only after the
thing is out of the hand, but the contact as soon as it is there. So the contact is needed to tell whether a thing was let go too early.

## With Coraplex

`EventWatcher` goes along with a plan. It names what a thing rests on, and for placing the surface below the place that it is brought to. When an action begins it also checks what the action needs from before it, and keeps in `not_ready` what is not so. segmind tells of contacts, and the fill level in CRAM of contents.

With the coordinator nobody has to add the watcher. `FlanaganExpert` goes along with each action that a step is about, and with the pickings up, placings and pourings inside it
(`only_in`). Afterwards the coordinator hears what did not come as predicted and which value that rested on, and what was felt. What is remembered is kept in `flanagan felt.json` and how the actions went in `flanagan seen.json`, in the
folder in which the systems keep what they find out. The cues for a prediction are the values that the coordinator holds for reliable.

When a goal state counts as reached:

| | |
|---|---|
| firm grip, carrying height | the movement of Coraplex has succeeded, and the contact event before it came and still holds |
| the surface carries it wholly | the same, for the movement that sets it down |
| above the vessel | the same, and in the world its top is higher than the vessel, and it is over it or beside it by no more than its own width |
| enough is in it | a step says so that knows how much is wanted (`has_enough`), such as that of `fill_to_level.py`. Otherwise "nobody said" |

`examples/carry_a_mug.py` has the PR2 carry a mug from the island to the table, without physics. Coraplex reports success both times.

| asked for | touches the table | is let go | comparison |
|---|---|---|---|
| on the table | 71.40 s | 71.95 s | all contacts as predicted |
| 24 cm above it | never | 69.95 s | the contact is noticed as missing at 69.80 s, and then it is let go before its turn |

`examples/pour_milk.py` has it take a carton of milk and pour into a mug. segmind only looks at solid things, so `StreamObserver` reads from CRAM's own model
of liquids whether something runs. The vessels need a fill level there (`HasFillLevel`), which CRAM's milk carton and mug do not have by themselves.
Coraplex reports success all three times.

| carton | tilted by | runs into the mug | comparison |
|---|---|---|---|
| 90% full | 1.85 rad, as Coraplex does it | 50.70 s to 55.75 s | both events as predicted, but it stopped once in between |
| 50% full | 1.2 rad | never | missing: less in it than predicted, tilt further |
| 30% full | 0.8 rad | never | missing, the same |

In between, CRAM lets nothing run, because it would have missed the opening. A real robot would have spilled there.

segmind took about 7 s of a run of 4 minutes, looking at every fifth tick. The watcher only watches. It does not stop the hand from opening. `../sensorimotor-for-coraplex` does that.

## How well a model does it

`api-test/` holds what was expected, written down by Claude before anything was asked, so it is no independent test. Haiku 5.5 was asked three times about each action on 27 December 2026.

| | right | asked a second time |
|---|---|---|
| 8 actions that the question was tried on | 24 of 24 | 1 |
| 12 others | 32 of 36 | 3 |

Only the contact events and their order were judged, not whether the forces, reasons or advice are true. In an earlier round, with 33 of 36, the three that count as wrong were all the stacked block: the model called the block below a
support and not a goal, which is as good. In the last round nobody looked at which they were. The first round gave 23 and 31. Two of the checks were wrong and refused good answers, and were put right.

Opening a fridge door by its handle was asked ten times after the question said that whatever was taken hold of is let go again, and that a door does not rest on what it hangs on: ten of ten
touch, open and let go. Before, two of three left out the letting go. The library was made before these two sentences.

For the library, Sonnet's first answers for picking up and placing broke a check, and the second ones passed.

## Limits

* Nobody notices a mug that is too full. In the first run above the carton held more than the mug, and CRAM loses the rest without a word. That is a
  question of how much fits, which the property system can answer.
* `Navigating` with an empty hand touches nothing, so there is nothing to say. With something in the hand it is `Carrying`.
* Another model, or the same one another time, may cut an action into other phases. Whoever builds on a phase should look for its event, `placing.event_of(SurfaceContact)`, and not for its name.
* Whether the fingers grip firmly and whether the surface carries a thing wholly is only concluded from a contact and a movement that is done. The simulation has no forces that could show it.
* A state in words, such as "open", is only the same as another if the words are the same.
* Forces and touch are represented, but nothing in the simulation can show whether they are right. Something too heavy cannot be noticed there either,
  because Coraplex fastens the thing to the hand.
* Too early and too late need the movement (`event.movement`), or somebody who gives the times (`expected_between`). Without that only the order counts.
* A heavier thing should also leave the table later. Nothing here calculates how much, since that needs the force with which the hand pulls.
* `EventWatcher` notices in time, but it does not stop the hand.
* A thing is recognised by its full name in the world, so two kitchens can each have a mug. Two things with the same full name are one to the memory, and a thing that was swapped unnoticed is wrong for one lift.
* People need several lifts for a thing whose look misleads or that moves oddly, says the paper. Here one is always enough.
* Friction and shape are a single number each, and that is little for a shape.

## Install and test

```bash
source /opt/cram-env.sh
cp -r /mnt/project-files/{sensorimotor-system,knowledge-core} /tmp && cd /tmp/sensorimotor-system
bash ../cram-env/install_systems.sh .. && pytest          # 102 tests, a few seconds
python examples/which_phase_waits.py          # needs neither a robot nor a key
python examples/carry_a_mug.py 0.24           # a minute
python examples/lift_and_remember.py felt.json 0.3   # and again with 0.45
python examples/pour_milk.py 0.5 1.2          # how full the carton is, and how far it is tilted
```

`knowledge_systems/sensorimotor` needs only KRROOD and what all systems share, see [shared](shared.md). `knowledge_systems/sensorimotor/digital_twin` also needs CRAM.
