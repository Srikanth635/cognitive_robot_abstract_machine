# The planner

You say what should be so in the end, as any condition in EQL. The planner compares that with the digital twin, works out from the frames what has to be done, and lets the robot do it with the actions of CRAM, looking at the world again after each step.

It names no action, no robot and no order of steps in its code, and single things only in the part that writes a set table as a goal. `test/test_nothing_is_named.py` checks that.

Before each step the coordinator can be asked how careful the robot has to be. The planner is a package of its own, and the code of CRAM, of the coordinator and of the knowledge systems is unchanged. Only `when_there_is_no_way.py` in `coraplex-comparison` got an option, `only_the_plan`, and can now be imported.

## Any goal

```python
reacher = Reacher.from_known(frames=Frames(), carrier=CoraplexCarrier(robot=robot))
cup = variable(Cup, domain=world.semantic_annotations)

reacher.reach_condition(condition=for_all(cup, SupportedBy(supported=cup.root, supporting=table.root)), world=world)
reacher.reach_condition(condition=IsOpen(part=door), world=world)
report = reacher.reach_condition(condition=IsNoted(thing=cloth, name="folded"), world=world)
report.missing_skills       # what would have to be done, and CRAM has no action for
print(report.plans[0])      # the whole first plan, as one plan of Coraplex
```

A condition can use `and_`, `or_`, `not_`, `exists`, `for_all`, and `GripperHolds`, `SupportedBy`, `RestsOn`, `StandsOn`, `InsideRegion` and `IsOpen`. For every other slot of the frames there is `IsNoted`: the planner can count on it, and nobody can see in the digital twin whether it is so.

## Setting a table

A set table is one way of writing such conditions, with the layout from the frames:

```python
settings = SettingsFromFrames(frames=Frames())
possible = PossibleTables(world=world, settings=settings)

goal = a(BreakfastTable)(people=2, table=...).from_(domain=possible.goals).first()   # "breakfast table"
goal = a(SetTable)(people=2, table=...).from_(domain=possible.goals).first()         # "set the table"

report = TableSetter(settings=settings, carrier=CoraplexCarrier(robot=robot)).reach(goal=goal)
report.reached_goal, report.still_missing
```

With `AdvisedCarrier` in place of `CoraplexCarrier`, the coordinator is asked before each step:

```python
coordinator = Coordinator(experts=all_five(world, "kitchen", keep=memory), memory=memory / "coordinator.json")
carrier = AdvisedCarrier(robot=robot, coordinator=coordinator, model=model)
```

With `BackendCarrier`, the open steps go to the language model backend (`language-model-backend/README.md`). The planner then only says which thing goes where:

```python
backend = LanguageModelBackend(robot=robot, coordinator=coordinator, model=model)
carrier = BackendCarrier(robot=robot, backend=backend)
carrier.errands      # what was brought, and why something was not
```

`table=...` is filled with a table that has room, a dining table first. What belongs on the table comes from the frames:

| Task | At each seat | For everybody |
|---|---|---|
| `BreakfastTable` | plate, knife, spoon, cup | milk, bread basket, jam |
| `SetTable` | plate, fork, knife, glass | jug, bread basket |

"Set the table" names no meal, and here it means dinner. `BreakfastTable` is a special case of `SetTable`, as in the frames. Any other meal works by its word, see below.

## Goals from the frames

What a goal contains is written in the frames, or a language model describes it once somebody asks for something new. The frames check that and keep it.

```python
reacher = Reacher.from_known(frames=Frames(), carrier=carrier, model=model)
reacher.reach_state(word="cleared", world=world, fillers={"place": table})   # written in the frames
reacher.reach_state(word="childproof", world=world)                          # described by the model

settings = SettingsFromFrames(frames=Frames(), model=model)
possible = PossibleTables(world=world, settings=settings, meals=("soup",))
goal = a(SetTable)(people=2, meal="soup", table=...).from_(domain=possible.goals).first()
```

`goals_from_frames.py` turns the rules of an end state, such as "used things are where used dishes go", into conditions in EQL, one for each thing in the digital twin that the rule is about:

| In the frame | In the digital twin |
|---|---|
| the kind that a rule is about, `Item` | everything whose annotation is of that kind |
| `target.location == home` | `SupportedBy` with the furniture where the frames say such a thing is kept. A shelf in a fridge counts as the fridge |
| `dish_place`, usually a `Sink` | what `fillers` says, or else the sink that is there |
| `target.held == False` | no hand `GripperHolds` it |
| `target.clean == True` | what somebody noted. If nobody did, it is named in `report.not_known_here` and nothing is done |

Which things a goal is about is settled when it is taken on. A place at a seat that nobody can make sense of, such as "on the lap", or furniture that is not here is named in `not_known_here` as well.

## How it works

1. **Areas** (`table_areas.py`). Words such as "right" or "back right" become areas on the table, as wide as what usually lies there. They are regions of the digital twin and move with the table.
2. **Compare** (`comparison.py`). EQL queries with the predicates of CRAM say what is in its place, and what is missing. A few centimetres off is fine, swapped cutlery is not. Any drinking vessel will do for a cup.
3. **Plan** (`planning.py`, `backwards.py`). Each missing thing is brought, seat by seat, and what everybody shares comes last. The planner works out by itself what has to be done first, see "Planning by needs". What is on the table already is used first, and then what stands in the open. If something is in the way, it goes to the middle of the table. The planner uses the actions and states of `krrood.planning`, so nothing moves while it plans.
4. **Ask the coordinator** (`advised_carrying.py`). For picking up and for putting down, it says how fast the hand moves, whether the thing stays upright, how far the hand stays away from what stands around, whether it lets go only on contact, and how far the base stays away from furniture. If anything is left open, the robot does not begin that step, and `advised.undecided` says why.
5. **Do and look again** (`carrying_out.py`, `putting_down.py`). Coraplex finds where to stand, which arm to use, how to grasp and how to move, all without collisions. Then everything is compared again. Nothing is brought to the same spot twice, and no door that did not move is tried again, so it always ends, and it says what is still missing.

If no way works with all of the advice, the distances give way step by step before the robot moves, and `advised.given_up` says what was given up.

A plan can be asked, too:

```python
step = variable(PlannedStep, domain=plan.steps)
entity(step).where(step.fulfils.seat == 1, step.fulfils.usual_type == Cup)
```

So can the advice:

```python
advised = variable(AdvisedErrand, domain=carrier.advised)
entity(advised).where(advised.succeeded)
```

## Planning by needs

The order of the steps is written down nowhere, and neither are the actions. What can be done is every action of the frames whose roles something in the digital twin can play (`repertoire.py`). What it needs and changes is what its frame says, and `meanings.py` says once for each slot what that means in the digital twin: `held`, `hand_empty`, `open`, `location`, `clear`, `present`. Everything else is planned with as a note, and named in `plan.not_checked`. The planner searches backwards from what is wanted (`backwards.py`).

Three things hold for any action, whatever the frames say: nobody reaches through a shut door, a handle is taken with a free hand, and two things are not in one spot (`physical_needs`).

So the milk in a shut fridge gives `open fridge_door, to take milk`, `bring milk to middle of the table`, `close fridge_door`. Two things from the same fridge open it once. What the robot opened it shuts at the end, unless the goal wants it open. Taking and putting down stay one errand, so that the robot knows how to hold the thing.

Needs and changes are conditions in EQL, held against a `State` of KRROOD. Each step can be asked why it is there:

```python
step = variable(PlannedStep, domain=plan.steps)
entity(step).where(HasType(variable=step.provides, types_=PartIsOpen))   # the steps that see to something being open
step.needed_by, step.provides.found_in, step.provides.said_by            # for which action, in which frame, from which model
plan.not_met        # what would be needed, and nothing brings about
plan.not_checked    # what the frames say is needed as well, and the twin cannot tell
```

**What is in front of what.** `shut_away.py` moves every door and drawer along its joint and looks at the shapes. What it would run into if that
is shut, and not if that is open, has to be opened first, and can only be shut last. So a drawer behind a cabinet door gets the steps "open the
door", "open the drawer", ..., "close the drawer", "close the door", in any furniture and without a name in the code.

## From the frames to the actions of CRAM

`skills.py` looks up which actions CRAM has, with what CRAM says about each. A language model proposes once for each action of the frames which of them carries it out, and which field stands for which role. The fields, the roles and the kinds of things have to fit. The links are in `skills.json`, with how often each has worked: 94 of the 95 actions of the frames were asked about with Claude Haiku 5.5, and it says honestly that CRAM has nothing for about half of them. A link that has never worked is only tried in simulation, and one that fails twice without ever working is given up.

`statements.py` writes the underspecified statement from the link. Each field is filled by what it can hold: a grasp that fits the hand, an arm that is free or that holds what has to be held, a free place. No action is named there. Pulling the arms in before and after each statement holds for any of them, since each begins with driving.

## The plan as one plan of Coraplex

`report.plans` has the whole first plan and each one that was different from what was left of the one before, with what was added and dropped (`written_plans.py`). `print(report.plans[0])` gives:

```python
# Plan 1
plan = Sequence(nodes=[
    ParkArmsAction(arms=robot.all_arms),
    MoveTorsoAction(torso_state=TorsoState.HIGH),

    # 1. open fridge_door, to take milk
    a(MoveAndOpenAction)(
        open_container=a(OpenAction)(
            grasp_candidate=a(GraspCandidate)(graspable=fridge_handle, grasp_pose=...),
            arm=...,
        ),
    ),
    ParkArmsAction(arms=robot.all_arms),

    # 2. bring milk to nightstand
    ...
```

It is there to be read and compared. The robot is given the same statements one step at a time, with the open fields filled with candidates, and plans again in between.

## Needs from a language model

If the frames know no action that brings something about, a model can describe one (`TableSetter(..., model=model)`, or `Reacher.from_known(..., model=model)`), with the question that the frames have for this. The answer is a hypothesis:

- It may add a step without asking.
- If there is no way with it, the planner goes without it, and `step.went_without` says so.
- If the step works all the same, that counts as evidence against it, and it is not used any more until a new `Reacher` is made.

**In the simulation.** The milk stands in a shut fridge, and nothing else is brought (`milk_in_fridge`, `simulation/results/milk_in_fridge`, 12 runs on 30 December 2026 with `CoraplexCarrier`, three at a time). The door was opened and shut again in 12 of 12 runs, and in 10 the milk stood on the table at the end. In the other two (runs 1 and 11) Coraplex put it down fast (12 cm/s instead of about 2) and let go too early. In run 11 the log shows it 5 mm above the table, which `SupportedBy` no longer counts as standing on it. Run 1 kept no log, but shows the same speed. Putting down was not changed here. The fridge was not tried with `AdvisedCarrier` or `BackendCarrier`, which put things down more slowly.

**How long it takes.** All 11 steps of breakfast in the apartment are planned in 11 s, against 6 s with the planner before, and they are the same steps. The next step takes less than a second.

**How sure the model is.** Before this was made generic, `TakingOut` was taken out of the frames, and Claude Haiku 5.5 was asked instead. Told only the name and that the thing is in the hand afterwards, it forgot the door in 2 of 2 tries. Told as well that the furniture has a door, as the planner does, it named the open door in 8 of 8 tries.

## The base version: everything on open surfaces

31 December 2026. Picking up, placing, moving with a thing and driving, and only with things on open surfaces. Nothing is in a drawer or a cupboard.
The environment is in `simulation/base_version/scene.py`, one for both tables: 14 things on the kitchen island, one on the bedside table, one on
the coffee table, and five things that nobody asks for. A lot with a number decides where each stands. Run it with
`python simulation/base_version/run.py dinner 1 <folder>`.

| Dinner for two, empty table, 10 things | In place | Time | Failed tries |
|---|---|---|---|
| First run | 3 of 10 | 60 min, the limit | not counted |
| Before the last repairs | 9 of 10 | 54 min | 105 |
| With all repairs | **10 of 10** | **22 min** | 3 |

One run each. Two to three other programs ran beside it. In the last run nothing leaned more than 2.5 degrees, everything was set down with 5 cm/s, and
nothing else was moved. Breakfast has not been run yet.

What was repaired, for any thing and any table:

- **The whole foot has to stand on the surface** (`HasWholeFootOn` in the world agent), not only the middle.
- **What is further in on the table comes first**, so that the arm does not have to get over what lies in front.
- **A thing keeps 3 cm away from what stands around its place, and leaves room for what is still to come there**, if the place has that much room.
- **Tall things are held near the top.** The forearm is low over the table otherwise.
- **The forearm may come as close as 2 cm while something is put down.** CRAM keeps it 5 cm away, and with that things stopped 1 to 2 cm above the table.
- **No more distance to a neighbour is asked for than the place leaves.**
- **The ends of the fingers stay above the bottom of what is held from above.** Before, no hold on a plate was free.

What is left: for cutlery the finger tips are up to 18 mm in the counter and the table in the simulation. CRAM lets the hand touch everything while it
takes or puts down something, so it does not see that. A real robot would hit the counter.

## The same result again and again

The generic planner with plain Coraplex, without coordinator and backend, on the evening of 30 December 2026. The files are in `simulation/results/generic`.

| | Dinner, half set | Breakfast, empty table | Breakfast, milk in a shut fridge |
|---|---|---|---|
| Runs with everything in its place | 5 of 5 | 2 of 2 | 2 of 2 |
| Written plan | the same each time | the same each time | the same each time |
| Time | 253 to 449 s | 630 and 633 s | 912 and 932 s |
| Largest tilt | 97° to 121° | 112° and 119° | 107° and 119° |
| Smallest gap to another thing | 0.3 to 0.6 cm | 1.5 and 2.2 cm | 1.4 and 1.6 cm |

Up to four programs ran at a time, so the times are only good for a rough comparison. Without advice things tilt as much as before. Coordinator and backend passed their tests with this version, and no whole table has been set with them yet.

Repeating the runs showed two faults that a single run had hidden, both fixed:

- **The jam jar was never picked up.** It is low, and beside it the arm gets too close to the table. Now each low or solid thing is offered from above as well, and a trial shows what works (`FittingGrasps`).
- **The jug sometimes did not count as standing on the table**, in 2 of 5 dinners. It was let go 7 mm above it, CRAM counts up to 5 mm, and nothing falls in this simulation. Things are now put down more exactly.

## With and without the coordinator

These runs are from the planner before it was made generic. The same with the generic planner, one run each on 31 December 2026, on a computer
that ran four other things at the same time:

| | Breakfast, coordinator | Dinner, coordinator | Breakfast with the milk in the shut fridge, backend | Dinner, backend |
|---|---|---|---|---|
| Things in their place | 11 of 11 | 5 of 5 | 10 of 11 | 4 of 5 |
| Largest tilt of anything | 8.8° | 2.1° | 3.0° | 6.9° |
| Fastest setting down | 5 cm/s | 5 cm/s | 5 cm/s | 6 cm/s |
| Time with thinking | 2625 s | 1315 s | 3096 s | 921 s |

- The breakfast with the coordinator needed a second spoon, and the milk leaned by 7.6°. Before it was 3.1° at most. Why is not known.
- With the backend the milk could not be taken from the fridge: tried from 288 places, most often the forearm would hit the door.
- With the backend the knife was not taken: the property system says that a sharp knife is held by the handle and away from people, and the
  coordinator saw a risk in each way that was left.

The runs before that:

The apartment, two people, CRAM's kinematic simulation with collision checks, one run each. Both ways use the same planner, the same grasps and the same choice of places. Only the advice differs.

![How far things tilt, and how fast they are set down](simulation/results/comparison.png)

| | Breakfast, empty table, without | with | Dinner, half set, without | with |
|---|---|---|---|---|
| Things in their place | 10 of 11 | 11 of 11 | 5 of 5 | 5 of 5 |
| Largest tilt of a cup, glass, jug or milk carton | 105° | 0.6° | 99° | 1.5° |
| Largest tilt of anything | 105° | 3.2° | 99° | 2.2° |
| Fastest setting down | 34 cm/s | 5 cm/s | 32 cm/s | 5 cm/s |
| Fastest movement of a thing while the base stands | 0.85 m/s | 0.49 m/s | 0.76 m/s | 0.34 m/s |
| Smallest gap to another thing | 1.4 cm | 1.5 cm | 0.8 cm | 1.0 cm |
| Time with thinking | 528 s | 1179 s | 171 s | 447 s |

- Most of the tilt without advice comes from pulling the arms in between picking up and putting down, as CRAM's `TransportAction` does. If the advice is to keep a thing upright, the arms are pulled in without tilting it (`drawing_in.py`): each hand goes over the spot of the floor where it is when parked, at whatever height the way of holding allows. Before 31 December the hand stayed as it was, over the counter, and the robot found no way out of there.
- Without advice, the second cup could not be put down at its seat and went to the middle of the table. With one run each, that may be chance.
- In three of the 16 steps with advice (both spoons and the glass, next to a knife) the distance to the neighbours had to give way, from 2 cm to 1 cm and to 0.4 cm.
- Three runs went on at a time, and the coordinator remembered some answers from trial runs. The times are only good for a rough comparison.
- `simulation/watching.py` measures all this from the digital twin and does not know the coordinator.

### With the language model backend

The same two tables with `BackendCarrier` and Claude Haiku, one run each on 30 December 2026:

| | Breakfast, empty table | Dinner, half set |
|---|---|---|
| Things in their place | 11 of 11 | 5 of 5 |
| Largest tilt of a cup, glass, jug or milk carton | 1.0° | 1.8° |
| Largest tilt of anything | 2.9° | 2.3° |
| Fastest setting down | 5 cm/s | 6 cm/s |
| Fastest movement of a thing while the base stands | 0.47 m/s | 0.41 m/s |
| Smallest gap to another thing | 1.4 cm | 0.6 cm |
| Time with thinking | 1309 s | 661 s |

- The backend also chooses how a thing is held, which `AdvisedCarrier` leaves to chance. Haiku wanted cups held from the side first. None of those grasps worked here, and a grasp from above did.
- Other programs were running at the same time, and some answers were remembered. The times are only good for a rough comparison.
- At first a cup held from above did not reach the far side of its seat. The robot now stands closer when the hand points down (`StandingToPutDown` in the coordinator).

### With physics

The same again with the [physics system](../physics-system/README.md) connected to the coordinator, one run each on 30 December 2026. It is on
unless `--physics off` or `--physics listening` is given. The files are in `simulation/results/with_physics`.

| | Breakfast, before | Breakfast, with physics | Dinner, before | Dinner, with physics |
|---|---|---|---|---|
| Things in their place | 11 of 11 | 11 of 11 | 5 of 5 | 5 of 5 |
| Largest tilt of a cup, glass, jug or milk carton | 1.0° | 1.0° | 1.8° | 2.3° |
| Fastest setting down | 5 cm/s | 5 cm/s | 6 cm/s | 5 cm/s |
| Smallest gap to another thing | 1.4 cm | 1.4 cm | 0.6 cm | 0.6 cm |
| Time with thinking | 1309 s | 1042 s | 661 s | 750 s |

- **Only listening, physics changed none of 300 decisions.** One differed from the earlier run, how the jam jar is held, and it differs in the same
  way in a run without physics.
- **Switched on, it changed one decision at each table**: the bread basket is now put down with a distance to the glasses, the jug and the milk
  carton, which would tip over. The model had seen nothing to mind there.
- No speed was lowered. The model had already chosen lower ones than physics asks for. The bounds matter once it does not.
- **In the first dinner run with physics the jug leaned 8.4°**, and physics was not the cause. After the drive the robot turns to face the
  place. Coraplex keeps things upright during the drive, and the coordinator during picking up and putting down, but during that turn nobody
  did, and the arm was pushed aside there to avoid a collision. How far depends on where the robot stands: the same movement
  gave 5.8° at one spot and 0.5° in the middle of the table. The coordinator now keeps things upright there too (`UprightWhileTurning`),
  which gave 0.5° at that spot, and 2.3° as the most in the whole dinner, with the same 95 decisions. The earlier run is
  `dinner_half_set_jug_leaning.json`.
- **After a failed attempt a thing leaned up to 16°**, because the arm that still held it was pulled in, or the other hand went on working. An
  arm that holds something is no longer pulled in, and what it holds is kept upright for as long as the other hand works. A test shows this;
  no whole dinner with such a failure has been run since.
- Cups and glasses have no fill level here, so physics cannot say how fast they may be carried. It asks for that to be measured.

The earlier results of this planner had no collision checks. With them, it turned out that:

- the way around the kitchen island is too narrow for a PR2 with its arms pulled in, so the things now start on the side that faces the table;
- plates, bread baskets and jam jars were grasped through their middle, where no gripper can close, so they are now taken at the rim;
- a hand did not fit between a spoon and a knife, so the places at a seat are now 2 cm further apart.

## What it cannot do yet

- The simulation has no forces: nothing slips, spills or falls. The base jumps from one point of its way to the next, so speeds are only measured while it stands.
- Coraplex needs a floor to plan the ways of the robot. The apartment has none, so the simulation script lays one.
- CRAM's collision checks stop with an error if a region hangs below a carried thing, such as the one on top of a plate. The planner removes it first.
- The things are simple shapes. The mesh of anything standing on the table has to be closed, or CRAM's `InsideRegion` stops with an error. The mesh of something wide or low has to be hollow, since it is taken at the rim.
- Tables are taken to be rectangles. Chairs are not looked at, so the seats are spread along the longer sides.
- Nobody checks whether a plate is clean, or which end of a knife points where.
- Things are still brought one by one, not two at a time.
- Opening goes to the upper limit of the hinge, as in CRAM's `OpenAction`. A door that opens to a negative angle is not opened.
- What a model said, and what spoke against it, is forgotten with the `Reacher`.
- That a mug will do for a cup is still in the code (`settings.py`), and so is the order in which one of several cups is chosen. Both are to become knowledge.
- Of the goals from the frames, the simulated robot has only cleared a small surface with one jar. Tidying, washing and wiping were planned, not carried out.
- In the test on unknown tasks most goals were not reached, see `../generic-plan/unseen-test`.
- Most links to CRAM have not proved themselves yet. `skills.json` says how often each has worked.
- A plan has at most six steps for one part of a goal.
- With advice, setting a table takes two to three times as long, because the coordinator thinks and tight places need more tries.

## Running it

CRAM's environment has to be active, and `bash ../cram-env/install_systems.sh ..` installs this and the systems that it needs.

```
python -m pytest
python simulation/set_table_with_pr2.py breakfast empty results/without_coordinator
python simulation/set_table_with_pr2.py breakfast empty results/with_coordinator --coordinator memory
python simulation/compare.py results
```

With `--backend memory` instead of `--coordinator memory`, the language model backend is used, and `--only Cup` brings only one kind of thing. With both, Claude Haiku is asked with the key in `CRAM_CLAUDE_API_KEY`, and `memory` is the folder where the answers are kept. If `CRAM_ANSWERS` names a folder, the runs share it: a question that any of them has put before costs nothing, each new one is a line with its tokens in `calls.jsonl`, and with `CRAM_ASK_NOTHING_NEW=1` none is asked (`simulation/asked_once.py`). The tests ask no model: what it said is in `test/recorded`, `test/recorded_with_backend`, `test/recorded_needs` and `test/recorded_goals`.

The meal is any word, such as `breakfast` or `dinner`, and the starts `empty`, `half_set`, `swapped` and `milk_in_fridge`, where the milk is in a shut fridge. That fridge was added for it, since a PR2 does not get from the table to the cabinets behind the kitchen island.
