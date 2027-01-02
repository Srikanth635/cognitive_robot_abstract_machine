# The coordinator, first version

It sits between the five knowledge systems (frames, properties, Flanagan, image schemas, causes) and the digital twin, and prepares **one step** of a plan at a time, whichever action of Coraplex it is: putting something away, picking it up, pouring, or one that no system has heard of. It decides what the plan leaves open, such as where the milk goes, into what it is poured and how fast the hand moves, says why, checks afterwards whether it went well, and learns by itself whose word to trust.

It runs beside the current plan. Nothing in CRAM and nothing in the five systems was changed.

## What it does

1. **Ask.** The language model decides which system is the expert for each open question, what to ask whom, and what has to be true after the step. Topics that warn of something are always asked, whatever the model says.
2. **Ground.** Every option is looked up in the digital twin: is there room, is a door shut in front of it, how full is the mug.
3. **Settle.** Always in this order:
   1. the world: what is measured as impossible is out,
   2. a warning, if the damage could not be undone and comes from this very option,
   3. the expert for that question, or a system that has earned to be heard before it. This does not count if another system says of its favourite that it does not suit, or if the expert only guesses,
   4. reasoning by the language model, which has to name what its choice rests on, and can say that none of the options will do.

   If nothing settles it, the robot does not begin, and says why.
4. **Learn.** The result is held against what was written down in step 1. If something went wrong, it works out whose mistake it was.

The coordinator knows nothing about households. It only knows what each system says it is for. The questions to the model, the form of the answers and the checks are fixed; what is in them comes from the systems and the world.

## When the model would have to know more

If the model has to choose between what is left (step 3.4) and would have to know something about the world for it, it picks from a list of known questions instead of guessing. It names the question and what to ask it of, one thing or every option, and writes nothing itself. The [world agent](world_agent.md) answers at once, and the model is asked once more with the answers:

| It can pick | Answered by |
|---|---|
| how full it is, how much goes into it | `FillLevelOf`, `RoomInside` |
| how large it is, how high its top is above the floor | `BoxAround`, `HeightOfTopOf` |
| what stands on it or in it, what it stands on or in, which room it is in | `StandsOn`, `CarrierOf`, `RoomOf` |
| how far its doors stand open, whether it is upright | `OpeningOf`, `IsUpright` |
| what somebody has noted of it | `NotedOf` |

* An answer never rules an option out by itself. It is one more fact that the choice can rest on, and says whether it is measured, only noted, or not seen. A shut cupboard in which nothing is known is "not seen", not empty.
* `step.looked_up` has each question with its answer and the model that picked it. What no known question covers stays a question in words in `step.missing`.
* What is kept is the predicate and what sort of thing it was asked of, not the sentence (`KnownChoice.to_look_up`). In a later step like it the world is asked the same without a model, and if the answers are the same, so is the choice.
* Right before the robot moves, the answers are looked up again. If one that the choice rests on has changed, it is chosen anew.
* The weight is not on the list: CRAM gives every body 1 kg of which nobody said anything.

Another question is another subclass of `KnownQuestion` in `coordinator/cram/action/known_questions.py`, and nothing else is needed.

```python
question = variable(LookedUp, step.looked_up)
entity(question).where(question.fact.holds == NOT_KNOWN)      # what the model wanted to know, and nobody can tell
```

## Handling things carefully

Besides what the plan leaves open, the coordinator decides which **ways of doing it** are added to an action. There are four so far. None of them says where the hand goes:

| Way | Added to | Its number |
|---|---|---|
| `keep_upright` | picking up, putting down | |
| `keep_away_from_others` | picking up, putting down, pouring | the distance to keep |
| `stop_at_the_level` | pouring | the level, unless the plan says it |
| `let_go_only_on_contact` | putting down | |

While something is lifted, the pose of the hand comes before `keep_upright`, since a thing can sit a little crooked in the fingers.

Each only says in words what it does. The model holds these words against what the systems say. A way is added if a system asks for what it does, or warns of what it prevents, and is left out if nobody does. If one system is for it and another against it, the expert counts. How fast the hand turns while pouring is one more open number.

How far the base stays away from furniture while it drives there is another, if the action is made with `drives_there=True`. It is `obstacle_clearance` of Coraplex's `PathPlanningNavigateAction`, from 0 to 10 cm. The digital twin says how much of it there is room for (`keeping_clear.py`), and standing positions with room for all of it are tried first. Where there is less room, the robot drives with half of it, or with none:

```python
take = OneAction(action=PickUpAction, ..., drives_there=True)
pick_up_with_any_arm(milk, context, take.obstacle_clearance)     # and the same for pour_with_arm and put_down
```

`PuttingAway.designator` passes it on by itself. What it changes, and what not: `with_care/OBSTACLE_CLEARANCE.md`.

```python
entity(decision).where(decision.is_added == True, RestsOn(decision=decision, statement=said))     # what was added, and who asked for it
```

`away.join(executor=executor)` puts them into the plan of Coraplex. Another way is another subclass of `Way` in `coordinator/cram/action/ways.py`, and nothing else is needed. The milk plan with all of it is `with_care/combined.py`, and how it did is in `with_care/RESULTS.md`.

### Fixed bounds from physics

A model reads "it is fragile" and chooses a speed, and may choose another one next time. The [physics system](physics.md) works
out a number instead, and that holds in the code, whatever the model chose or an earlier step remembered:

```python
guard = PhysicsGuard.keeping_in(folder="memory", switched_on=PhysicsTopic)      # all of it
coordinator = Coordinator(experts=all_five(world, "kitchen", keep="memory"), guards=[guard], memory="memory/coordinator.json")
```

| Switch (`PhysicsTopic`) | What it does |
|---|---|
| `LANDING` | The hand lowers the thing no faster than two thirds of the landing that it surely bears. If it does not bear to fall as far as the hand may be too high (5 mm), the hand opens only on contact |
| `NEIGHBOURS` | What stands around and surely tips over when it is touched at its top is a reason to keep away, with the full distance |
| `GRIP` | Each finger presses as hard as holding the thing takes, see below |
| `CONTENTS` | An open vessel is lifted and carried no faster than keeps its contents in. Never slower than 0.05 m/s: then a warning says that it may still spill |

- **It only makes a decision more careful.** A smaller number stays, and so does a way that is added already.
- **If physics cannot tell, nothing changes.** The step says what would be worth measuring (`Bound.worth_measuring`).
- **What is switched off is still written beside the decision** (`Decision.beside`), and no model hears of it. With everything switched off,
  none of the 300 decisions for the two tables changed, see the planner's README.
- **A replaced decision says so**: it is settled by `By.BOUND`, names the bound, and keeps the one before as `earlier`. If the bound rests on a
  model's estimate, such as how hard a landing a mug bears, the value still counts as a hypothesis.
- **It learns from every step.** `Coordinator.pass_on` hands what was measured (`Ending.measured`) to `Guard.learn`. So far that is the weight of
  what was carried in MuJoCo, and the next bound goes by it instead of the estimate.
- The coordinator remembers the number before the bound, so another thing or a better estimate gets its own bound.

```python
bound = variable(Bound, coordinator.stored)
entity(bound).where(bound.counts, SaidBy(statement=bound) == None)  # what counts and rests on no model
```

The milk plan (`with_care/combined.py --physics on`) succeeded with it: the mug was 79 % full of the wanted 80 %, and the milk stood in the
fridge. A first try had stopped before the last part, because Haiku said once that no distance was enough. That was no decision of physics. One
such answer out of three does not stop the robot any more, two do.

Another system that works out bounds is another subclass of `Guard` in `coordinator/guarding.py`.

### If a system breaks that could have warned

That properties, causes or physics say nothing because they broke does not mean that there is nothing to mind. By default the robot goes on, as
carefully as it can, and everything that the broken system could have said something for is marked (`Decision.is_risk_known` is False,
`unsure_because` says why):

| What is open | What is taken |
|---|---|
| Speed while something is touched or set down | at most 0.02 m/s |
| Speed of the hand otherwise | at most 0.05 m/s |
| Turning while pouring | at most 0.05 rad/s |
| Distance to others | the full distance |
| A careful way, such as keeping upright, that nobody spoke against | added |
| What is chosen, such as the place | stays, and is marked |
| How firmly the hand presses | stays unset, and is marked (`Step.unsure_of`) |

- If physics breaks, only what it bounds is concerned. If properties or causes break, that is everything.
- A step that a working system would have forbidden goes on too. To have the robot stop instead, make the coordinator with
  `if_a_system_breaks=IfSystemBreaks.HOLD_STILL`.
- The two speeds are `CarefulSpeed` in `coordinator/cram/action/describing.py`. What broke is in `Step.broken` and in `coordinator.stored`.

### Right before each step

`Step.recheck()` asks properties, causes and physics once more, and not only the world. If a warning or a bound is another one than before, the ways
and numbers are decided anew, and the place too if it was a warning. If a system breaks only now, what it said before still counts, and the
careful values are taken besides. In the kitchen of the tests it takes about 0.2 s, and no model is asked as long as nothing changed.

### The inner world looks on

The [inner world](inner_world.md) tries in MuJoCo, with forces, whether a thing can be put down where CRAM wants to put it. Here it only
listens: it writes down what it would have changed, and CRAM decides as if it were not there.

```python
from kr_systems.coordinator.cram.action.listening import InnerWorldListener, PutDownNote

listener = InnerWorldListener.keeping_in(folder="memory")
coordinator = Coordinator(experts=experts, guards=[guard], listeners=[listener], memory="memory/coordinator.json")

note = variable(PutDownNote, coordinator.stored)
entity(note).where(note.would_have_changed == True)   # what it would have refused
```

- **To switch it off**, leave it out of `listeners` or set `listener.is_listening = False` before the plan is joined. In `with_care/combined.py` it is
  `--inner-world off`.
- **It looks at putting down only**, and only at candidates that CRAM's own trial accepts.
- **If it cannot tell or breaks**, the note says so (`would_have_changed` is None) and the plan goes on.
- **It takes time**, since the plan waits for each trial (`PutDownNote.seconds`). What it found out is kept in `memory/inner world` and used again.
- **No decision changed** in the test, `test/test_inner_world_listens.py` of the language model backend: the decisions were the same with and without
  it, also when it said that the vase falls and when it broke. The bodies ended within 5 mm of the run without it. Two runs without it were
  already up to 1.9 mm apart.

The milk plan (`with_care/combined.py --seed 1`) succeeded twice with it, and it looked on at both times the milk was put down. The first time it
objected to the place in the fridge, wrongly: it cut a movement off after 8 seconds, before the slow hand had let go. That is fixed, and the second
time it had no objection. Before it may decide, more runs should show how often it is right. The files are in
`with_care/results/inner_world_listens`.

Notes are kept in `coordinator.stored` while the coordinator lives, and not in its memory file. Another system that looks on is another subclass of
`Listener` in `coordinator/listening.py`.

### How firmly it is held

Coraplex has no parameter for a press in newtons, so this is a decision beside the fields of the action (`step.settings`):

| What physics knows | What happens |
|---|---|
| The thing surely bears the press that holding it takes | That press: a margin of 1.5 against slipping, and the weight of a finger on top, since the motor may have to carry that too |
| Nobody knows what it bears | The same press, with a warning |
| It may slip or break | A press in between, with a warning that says both numbers |
| Even in the best case it breaks before it is held | The step does not begin. The backend stops with `RISK_OF_DAMAGE` |
| Mass or friction are not known at all | Nothing is set, and the step says what to measure |

In MuJoCo the press becomes the limit of the hand's motor as soon as the thing is picked up (`pressing.py`). In CRAM's usual simulation, which
knows no forces, it only stands in the step. On a real robot nothing uses it yet. To undo it, leave `GRIP` out of `switched_on`.

**The fingers also have to close as slowly as was decided.** In MuJoCo Coraplex forgets that speed, and the fingers then hit an egg with 23 N
that they hold with 5 N. `closing.py` hands it on.

`with_care/grip_in_mujoco.py` lets CRAM's HSR carry things from a counter to a table, 30 December 2026. In the three runs with each thing, mass
and friction are the worst, the middle and the best of what is known or was estimated. With physics the fingers close at 0.1 rad/s. CRAM's
own way is all that the motor has, at CRAM's own speed. The files are in `with_care/results/grip`.

| | It surely bears | Held with, physics | Highest press, physics | Held with, CRAM | Arrived standing, physics | CRAM |
|---|---|---|---|---|---|---|
| Egg | 8 N | 4.9 N | 7.5 N | 104 N | 3 of 3 | 3 of 3 |
| Apple | 20 N | 7.3 N | 12 N | 157 N | 3 of 3 | 3 of 3 |
| Milk carton | 40 N | 13 N | 20 N | 147 N | 3 of 3 | 3 of 3 |
| Bottle, with a warning | 20 N | 27 N | 29 N | 132 to 137 N | 3 of 3 | 3 of 3 |
| Vase, with a warning | 10 N | 28 N | 42 N | 158 N | 2 of 3 | 3 of 3 |

- Where physics was sure, all 9 were held and pressed less than they surely bear.
- The vase that was lost weighed 4 kg and was as slippery as was thought possible. That takes 49 N, and it surely bears only 10 N, which
  the warning said before. Weighing the vase would settle it.
- What a thing bears is a model's guess. MuJoCo shows the press and does not break anything.
- The weight of the fingers matters: an egg held with 1.3 N, which is enough for the egg alone, slipped out on the way.
- The carton stood 2 to 3 cm beside its place with physics, and less than 1 cm with CRAM's press.

### If a surface is higher or lower than believed

With `let_go_only_on_contact` a thing is set down where the surface really is, up to 3 cm lower or 5 cm higher than told. Further off, the hand stays closed, the report says why, and `put_down` does not try that place again. What tells whether it stands is a `SenseOfTouch` (`touching.py`):

```python
Helpers(..., touch=SeenInTheTwin())                                       # the default, right as long as the heights in the digital twin are
Helpers(..., touch=FeltInMujoco(simulator=simulator, world=world))        # what the physics pushes up, from touching_in_mujoco.py
```

A real robot needs one more subclass that reads its force sensor. There is none yet. Results: `with_care/UNEXPECTED_HEIGHTS.md`.

### If a try has failed

CRAM tries every candidate in a copy of the world without forces. Whoever tries it in a simulation with forces, such as MuJoCo, can tell the
coordinator how that went, while the step still goes on:

```python
watch = WatchedTry.join(one=one, executor=executor)          # coordinator/cram/action/why_it_failed.py: sees what touches what
...                                                          # the try, which ends with a failure or not
step.learn_from_try(worked=False, source=watch.source, causes=watch.causes(failure=failure))
```

1. **What failed and why.** If a movement did not get on, it is the decided number that stands in that very movement, such as the speed of
   the opening hand. A speed that is as high as usual is not blamed for being too low. A turn that got stuck is not blamed on a
   speed along a line. If no number fits and something was touched on a drive,
   it is the distance to obstacles. Otherwise it is only noted for the place or the grasp, which stays possible, since another spot may do.
   An action that is done can still end badly: `watch.leaning_at_the_end` says what the robot has touched and is still not free from then, so that
   no other action can begin.
   The causes are asked as well (`Expert.explain_failure`). They say which of the decided numbers brought about what was seen, and which way to go. What the
   onlooker found about the same number counts more.
2. **It is kept** as a `FailedValue`: the sort of step, the value, what went wrong (`WentWrong`), where to look instead (higher, lower,
   another), who has seen it, and the evidence. One more failure speaks for it, and a try in which the same value works speaks against it.
3. **Something else is taken.** The model hears what failed and why, and an answer that is too close to it is refused (within a tenth of the
   range, or on the wrong side). If no model can be asked, or it insists, a rule goes a tenth of the range further, and twice as far with every
   failure (`By.FAILED_TRY`). The decision rests on the failure, so one can ask why. Bounds from physics still come first.

**One failure is weak.** It holds in this step, and in later ones of just the same sort (`Situation`) that are carried out in a simulation too.
In any other sort of step it is only told to the model. For a step on a real robot, a simulated failure rules a value out only after three
more failures than successes, and a real one at once. Careful ways, such as keeping something upright, are never dropped because of a failure.

### Looking along the way of a drive

Coraplex keeps the way free for the base, and a trial puts the base from point to point. `looking_along_the_way.py` looks at the whole way with
the arms as they are and what the hands hold, before every drive that is tried. If anything would come closer than 1 cm to something, the
candidate is passed over and Coraplex takes its next one. The base is moved as Giskard moves it: both axes and the turn at the same time. It takes
about 3.5 s for a drive, and nothing if no part reaches further than the base. For the PR2 it sees only what the hands hold, since the digital
twin counts its arms to the base. Its arms are part of the way that is planned, see below.

### Ways that the whole robot fits along

With its arms pulled in the PR2 is 1.5 m wide but only 0.8 m deep, and Coraplex plans a way for a circle around the base.
`world/world_agent/ways_for_the_robot.py` holds the shape of the whole robot, with its arms and what it holds, against everything around, in layers of 10 cm, for
24 ways of being turned. So a base that drives sideways gets through where the circle does not, and one that cannot is not sent there. One look
at the room tells the way to every place. It takes 1 to 3 s, and nothing as long as nothing has moved. Each part keeps the distance that the
rules of the digital twin ask for. Where the robot stands with an arm over a table, the layers are too thick, and the straight line to the next
place with room is looked at with the exact shapes. `NavigateWithArmsAction` (`keeping_clear.py`) drives along such a way, and a standing
position without one is not tried.

If the robot stands so tight that nothing can be said of where it begins, Coraplex's own way is driven, and the inner world and the tries
still look at it. The way holds for the arms as they are when it is planned. Pull them in before, as the planner does before every errand.

### What is known before a try

Coraplex writes out where the hand goes when it builds an action. `reach_before_trying.py` reads these poses, whatever the action is:

- **Reach.** `reach_of_an_arm.py` of the world agent works out from the joints and their limits alone whether the hand gets to all of them, one after the other,
  also while a drawer moves with it. A candidate that does not is passed over in 0.1 to 0.3 s, and the reason names the joint. It says nothing
  about what the arm would touch.
- **Room for the wrist.** The robot keeps every link but its fingers away from everything, also from what it takes hold of. The HSR stopped
  1.2 cm before a drawer handle because of that. Now the wrist may come as close as it has to with the hand at the goal, and no closer. If it
  would be inside of something there, the candidate is passed over.
- **Where the hand is.** CRAM lets the hand touch whatever is around a handle, however deep. With some ways of holding one it was 2 cm inside
  the worktop. Those are passed over, unless every way of holding the thing is like that, as with a knife that lies flat on a table: then the
  fingertips are up to 2 cm in the table in simulation, and a real hand could not do it.
- What a drawer has moved by then counts where it is by then, and one pair of bodies has one distance in all actions that are inside each
  other, since CRAM refuses anything else.
- **Backing off.** After a handle is let go, the hand goes back until its fingers are past it, and not by a fixed distance.

### Where the robot stands to reach something

Coraplex samples standing positions at one distance from where a thing is. What is low is only reached from closer, and a drawer that is out is
only pushed in from where the robot also stands well for the shut end. `hand_on_its_way.py` writes the action out as Coraplex does and reads where
the hand goes from the beginning to the end, whatever the action is. `SampledStanding.samples_in_reach` then samples around both ends of this way, and
closer too, and keeps the positions from which

- an arm gets along the whole way with one of the ways of holding (from the joints alone),
- the base is out of the way of what comes out, such as the drawer itself,
- the base is not pushed away (`room_for_the_base.py`). CRAM keeps it 15 cm from things, and closer to them it never gets done with facing the
  thing. If there is no such position, the closer ones are tried as well, those with most room first. This holds for putting something down too.

Only the ways of holding that are in reach from a position are tried there. It takes 5 to 90 s for a thing, more if few positions are good. A
position is not looked for in this way when the thing is put down, nor by the statements of the planner that work without the backend.

### Looking ahead to where it goes

What is put down in one direction only, such as a fork beside a plate, turns the hand along with it. An HSR can take a fork with the hand leaning
either way, but puts it down with only some of these grasps. `next_place.py` therefore keeps the grasps that
work from most of the positions where the base is free, both where the thing is taken and at the next place of the plan. Of these, it
keeps the ones whose wrist is at least 2 cm from everything there, so that the hand does not lean over the glass beside a knife. If no grasp
is left, all of them are tried.

### Lifting something out

CRAM lifts everything by 10 cm. `lifting_out.py` looks at the wall between a thing and the place where the robot stands, as in a drawer or a box,
and has it lifted above that. A thing stays at this height until it is put down, so the walls around the next place count too: an open drawer
is entered from above and not run into. If the arm does not get up that far, the lower height is tried next. It works for any thing in anything that is open at the top. The backend uses it whenever the plan leaves
`retreat_distance` open.

## What it knows of the robot

**The robot** is told to the model by what it can do (`RobotAbilities`), as the world agent reads it from the digital twin, and never by its name. What was
decided for one robot is also used for another whose hands and base do the same, with openings that differ by less than a quarter.

## What it learns from surprises

No model is needed to notice any of this.

* **Before the robot moves**, the size and weight of each thing in the digital twin are held against what all systems know of its type (`Step.surprises`). What lies far outside says that the thing is no such thing, or that somebody was wrong about the type (`Suspected`). What was measured is told to the other systems for the next thing of the type. A surprising size is only told once three things agree on it.
* **After a step** that nobody can explain, `Tracing` compares what it rested on with earlier steps of the same action. What all failures share and no success rested on is doubted, if it is the only such thing after two failures. A motion that failed shows nothing of that.
* **If everything held**, or if a result has never come out, a `KnownGap` is kept. Before the next such step a model is asked once whether the result has to be so, and what should have been asked besides. Everything else stays as it was.

## Whom it trusts

It trusts the expert until another system has turned out right more often on the same sort of question, for example "goal_pose of PlaceAction". It changes its mind once it is 95 % sure, which takes four clashes in a row, and goes back by itself if that stops being true. Each change keeps the runs behind it and can be undone. Trust never overrules the world or a warning. The option that lost can be tried to find out who was right, but only in simulation.

## Asking it in EQL

These are CRAM's own `entity`, `set_of`, `variable` and predicates.

```python
decision, said = variable(Decision, coordinator.decisions), variable(Statement, coordinator.said)
set_of(decision, said).where(SpeaksAgainst(statement=said, decision=decision))       # what spoke against what was decided
entity(decision).where(SettledBy(decision=decision) == "reasoning")                  # what only rests on reasoning
entity(decision).where(not_(ReachedTheAction(decision=decision)))                    # what got lost on the way

failed = variable(FailedValue, coordinator.stored)
entity(failed).where(failed.went_wrong.trouble == Trouble.TOUCHED)                   # what was in the way in some try
set_of(decision, failed).where(RestsOn(statement=failed, decision=decision))         # what was taken instead, and because of what

change, clash = variable(TrustChange, coordinator.trust_changes), variable(Clash, coordinator.clashes)
set_of(change, clash).where(IsBehind(clash=clash, change=change))                    # why it trusts whom
```

More of them are in `test/test_queries.py`.

## What it keeps, as objects

What it finds out is kept as objects that are linked to each other, and never as text to search in. Each system's part has the structure of that system:

| From | Kept as | With links to |
|---|---|---|
| frames | `SlotFiller`: frame, slot, filler, rank | |
| properties | `DispositionOf`: role, trait, care or unsuitable | |
| Flanagan | `PhaseOf`: action, name, what moves, what ends it | its subgoal (`ConditionOf`), what is corrected if that is missing (`CorrectionOf`) |
| image schemas | `SceneOf`: action, number | its schemas (`SchemaOf`) |
| causes | `MechanismOf`: action, effect | its rules (`RuleOf`), and each rule to its conditions (`VariableIs`) |
| the coordinator | `KnownPlan`, `KnownMeaning`, `KnownNumber`, `KnownChoice`, `KnownAnswer`, `KnownEnding`, `KnownGap`, `KnownSize`, `FailedValue` | the `Situation`, what was said, and the option, number or way that it is about |

The file is a graph. Each object is in it once, with a key, and whatever refers to it holds that key. So it can be drawn as nodes and links later without changing anything.

```python
kept = Experience(path="memory/coordinator experience.json")
phase, meaning = variable(PhaseOf, kept.objects(structure_class=PhaseOf)), variable(KnownMeaning, kept.meanings)

entity(phase).where(phase.subgoal.relation == "touches")                             # which phases are over once two things touch
set_of(phase, meaning).where(meaning.what == phase, meaning.says == Says.TAKE_CARE)  # what these phases ask to be careful with
entity(meaning).where(LinksTo(known=meaning, structure=Part(role="graspable", kind="Egg")))   # whatever hangs together with eggs

filler, slot = variable(SlotFiller, kept.objects(structure_class=SlotFiller)), variable(KnownSlot, known_slots(frames))
set_of(filler, slot).where(slot.frame.name == filler.frame, slot.name == filler.slot)     # and on into the frame system itself
```

More of them run in `robustness/ask_what_is_kept.py`.

A step finds earlier knowledge by comparing these objects part by part. Amounts count as alike if they differ by at most 25 %. The reason that a model gave is kept beside it as a note for people, and nothing is found or decided by it. **The one text that is still compared** is the task itself, such as "Put the graspable away", since that is how a person gives it.

## Using it

```python
coordinator = Coordinator(experts=all_five(world, "kitchen", keep="memory"), memory="memory/coordinator.json")
away = PuttingAway(coordinator=coordinator, context=executor.context, graspable=milk, arm=arm, intention="Put the milk away")
with coordinator.asking(model):
    away.step.prepare()
    away.join(executor=executor)
    ...                                  # the plan runs, with away.designator as its last step
    away.finish(done=True)
```

Any other action goes the same way. Only the fields that the plan has decided itself are given:

```python
pour = OneAction(action=PouringAction, things={"source_container": milk}, open="target_container", told={"substance": "Milk"}, intention="Pour milk into something to drink from", ...)
```

`pour.candidates` is then the domain of `target_container`, as `away.places` is that of a place. `robustness/carried_out.py` does a whole plan like that.

### How something is held

If the way of holding a thing is left open, the coordinator chooses it like any other open choice:

```python
take = OneAction(action=PickUpAction, things={"grasp_candidate": milk}, open="grasp_candidate", followed_by=PouringAction, intention="Take the milk", ...)
take.step.prepare()
take.designator                          # for Coraplex: the exact grasp, the arm and where to stand are open in it
```

- **The choices** are by the handle, at the rim, around it from the side, and around it from above, as far as the thing has them. What rules one out is measured by the world agent: it does not fit between the fingers, or the open hand would run into something. That a finger reaches into the contents or that the hand is over the opening is a reason for the choice, and rules nothing out.
- **`followed_by`** says what is done with it next. Milk that is poured next is held from the side.
- **Coraplex** gets the grasps of the best way, with every arm that has room, and tries them. The grasps are ordered with CRAM's `GraspCloseness`. If none can be carried out, the coordinator names the second best way.
- **The arm** is chosen by Coraplex alone. Our systems have no preference for one.
- Without `open="grasp_candidate"` nothing is different from before.

What it cannot do: a plate that lies flat on a table is ruled out from every side, because it has to be tilted or pushed over the edge first. Coraplex always opens the hand fully, so a PR2 finger does not fit into a narrow mug at the rim.

## Who decides what

Our systems say things in words, and set speeds, how full, and how far to stay away. Every coordinate comes from CRAM:

| What | Who works it out |
|---|---|
| the thing, the surface, "where it stood", "right of the vase" | our systems, the plan or a person, in words |
| speeds of hand and fingers, how full, how far away from others, and from furniture while driving | our systems, as numbers for Coraplex and Giskard |
| free points on the surface | `sample_points_from_surface` of the digital twin, in its order |
| which of them are "right of the vase" | the digital twin's own predicate `RightOf`, in EQL (`spots.py`) |
| by which part something is held, and from where the hand comes | our systems, if it is left open |
| the exact grasp for that | CRAM's `GraspCandidate`s and `GraspCloseness`, and Coraplex tries them |
| where to stand, with which arm | Coraplex's `ReachabilityLocation`, of which the digital twin leaves those where the robot fits (`is_pose_free_for_robot`) and that it has a way to (`navigable_space`). For something held from above, it stands closer, since a hand that points down does not lengthen the arm. Coraplex tries each |
| over the mug, tilted, upright again | the two poses of Coraplex's `PouringAction`. Ours says when to wait and when it is enough (`pouring.py`). Where no level can be measured, the vessel is tilted by Coraplex's angle, and ours adds the way back to its first pose (`careful_execution/turn_upright_after_pouring.py`) |
| where and how it is set down | Coraplex's `PlaceAction`. Ours only says to stop once it stands, and to go on down for up to 3 cm if it does not. Giskard moves the hand, and Coraplex works out from where the thing really stands how the hand leaves (`setting_down.py`) |

```python
beside = SpotInWords.from_robot(side=Side.RIGHT_OF, other=vase, robot=robot)
away = PuttingAway(..., spot=beside)

entity(point).where(RightOf(point=point, other=there, point_of_view=seen_from))      # what is asked of the digital twin
```

"Right of", "left of", "in front of", "behind" and "near" work. For "near the edge" CRAM has no predicate, and `Side.from_words` says so. `arm` can be left out, and `with_care/named_only.py` does the whole milk plan like that. What this changed, and what CRAM has no method for: `with_care/GEOMETRY_TO_CORAPLEX.md`.

Results: `with_care/NAMED_ONLY.md`, and in another kitchen `with_care/SECOND_KITCHEN.md`.

`coordinator` is the coordinator itself and knows neither CRAM's robot plans nor the five systems. `coordinator/cram` connects it to them. What it wants to know of the world for a step, it asks the [world agent](world_agent.md). `OneAction` makes one for each step, or takes the one given as `world`, so that all steps share it. What moves the robot, watches it or rehearses in a copy of the world still uses CRAM directly. `cram-env/install_systems.sh` installs it together with all that it uses.

Tests: `python -m pytest`, 256 of them in about eight minutes, or a third of that with `-n 4`. No language model is asked in them; what Claude Haiku said to exactly these questions is in `test/recorded`. 13 of them are skipped unless `sensorimotor-for-coraplex/three-systems` is on the `PYTHONPATH`.

## The rules that the code keeps

The code keeps the code of conduct in CRAM's `README.md` and the longer rules in its `AGENTS.md`. Before a change is done, run these with CRAM's environment active and the systems installed:

```bash
krrood format $(find src -name "*.py")
basstler code-rules check --all-lines $(find src -name "*.py")    # it finds nothing at present
```

Do not check the scripts beside `src`: they are experiments, and only the code in `src` keeps all of the rules.

It departs from them in one respect on purpose. If a system fails with an error of whatever kind, `Coordinator.pass_on` and two methods of `Step` catch it, so that the step goes on with the others. So does `CausesExpert.wants_to_know`.

## How robust it is

See `robustness/RESULTS.md`. What had to be true was written down before, in `robustness/CONDITIONS.md` and, for the same scenes with kept knowledge, in `CONDITIONS_KEPT.md`.

## The comparison

One run each in CRAM's apartment, with the same helpers for careful handling in both plans.

| Kitchen | Current plan puts the milk | Coordinator puts the milk | Its own verdict |
|---|---|---|---|
| usual, seed 0 | into the fridge | into the fridge | as wanted |
| usual, seed 0 again, from memory without a model | (same as above) | into the fridge | as wanted |
| usual, seed 1, from memory without a model | into the fridge | into the fridge | as wanted |
| fridge full from the start | on the island countertop | on the other countertop | second best |
| fridge filled while the robot carries the milk | on the island countertop | on the other countertop | second best |

In every one of these runs nothing was spilled or knocked over, the milk stood upright, and it was set down at 0.1 m/s. The measurements of every run are in `kitchen/results`.

What to read from it:

- **It does as well as the current plan, not better.** In the usual kitchen both put the milk into the fridge. If the fridge is full, or is filled while the robot already carries the milk, both go on to a countertop.
- **What is new is why.** Each decision has its reason, what spoke against it, and a check afterwards. Going to the countertop is called "second best", not a success.
- **It costs time at first.** This was measured before knowledge was kept, see `with_care/RESULTS.md` for the times now. Asking the model takes about 70 to 110 seconds before the robot moves. In the same situation again it takes about 6 seconds, asks nobody, and decides the same.
- With seed 2 the current plan fails while opening the fridge. That is before the step that the coordinator decides, so I did not run it there.

These are single runs, and too few for statistics. The two plans also took different countertops, because they break a tie differently: the current plan takes the closest one, the coordinator the first one.

## What went wrong on the way, and is fixed

- Decided speeds never reached the action, because another helper wrote its own first. The coordinator's own check found this.
- It stopped if two places were equally good. Now it takes the first of them and says so.
- What the property system found out was forgotten after each run, so the same kitchen led to another question and maybe another answer. It is kept in a file now.
- The digital twin gives the doors of a wardrobe in no fixed order, with the same effect. The closest door counts now.
- Once the model took image schemas as the expert for the place. The rule for choosing the expert is clearer now, and in 12 of 12 tries it was the frames.

## What it cannot do yet

- **One step at a time, with one open thing or place in it.** The numbers can be any number. It does not plan ahead over several steps.
- **It learns from a try only what it can tell apart.** A grasp or a place that failed is noted, and not avoided. Nobody finds out yet that a
  grip was too weak by how something slipped.
- **Nothing is known about forces.** This simulation cannot show grip, weight or slipping, so the coordinator says "not known" and learns nothing about speeds. There is a place for that evidence (`Source`, and the measure "something pressed on it harder than it bears"), and nothing is connected to it.
- **What it keeps is mostly still a hypothesis.** What each system and the coordinator keep from a run, and how it is used again, is in `with_care/RESULTS.md`.
- **Looking back at their own statements** is something that only the Flanagan system can do in this simulation. It goes along with every picking up, placing and pouring and compares the contacts with its predictions. The others would need runs that can contradict them.
- **The speeds are the model's reasoning.** They differ a little when it is asked anew, for example 0.05 or 0.1 m/s for setting down. Where it finds nothing to mind, the current plan's own careful number stays.
- If a second door had to be opened for the next best place, it is skipped, as in the current plan.
