# The inner world

Before the robot puts something down, this system copies the few things around it into MuJoCo, lets the end of the action happen there, and
says what was touched, pushed, tipped over or dropped. It builds on the [physics system](../physics-system/README.md), whose formulas stay the
quick first check. It never changes the digital twin.

```python
from kr_systems.inner_world import ActionTrialWithForces, InnerWorld

inner_world = InnerWorld(folder=Path("trials"))
found = ActionTrialWithForces.join(executor=executor, inner_world=inner_world)   # before executor.compile
...
found.verdicts[0].goes_well
```

CRAM tries every candidate of an underspecified action in a copy without forces. `join` adds a second trial, with forces, for those that
passed. At first it only listens: with `counts=True`, a candidate that harms something is given up and CRAM takes the next one.

## How it works

1. **The movement** comes from CRAM's own trial. Only its end is used: from 15 cm before the goal until the hand has left.
2. **What is copied** is asked in EQL: whatever is within 3 cm of the movement (real shapes), what carries it, and what stands on it. If
   something is pushed towards what was left out, the trial is repeated with that as well.
3. **Weight and friction** are facts with one likely value and a range. The digital twin counts most, then what was measured, then the
   estimate: the weight from the property system, the friction from the physics system. The range covers both systems.
4. **One trial** with the likely values. A second one, with the friction at its high end, only if something was touched, stayed upright, and its friction is an estimate.
5. **Every trial is kept**, with all that is needed to repeat it: shapes, places, movement, and weights and frictions with their origin, in SI units.

```python
trial = variable(PutDownTrial, domain=inner_world.trials)
entity(trial).where(trial.placed == "milk", TippedOver(trial=trial, name="vase"))
```

`TippedOver`, `FellDown`, `WasTouched`, `WentWell` and `MovedBy` can be asked. Unfinished trials are kept, marked, and answer nothing (`== None`).
`inner_world.repeat(trial=..., setting=Setting(without=("vase",)))` runs a kept trial once more with one thing changed. The new one says what
it was compared with, and `setting.changes_from(...)` what is different.

## When a trial is used again

| | |
|---|---|
| Same things, places (3 mm), movement, weight and friction (2 %) | yes |
| The same, but slower or with less friction, and nothing was touched or harmed | yes |
| Faster, more friction, another place | tried again |

## How well it does

`comparison/with_robot_runs.py` holds it against 10 earlier runs of the whole robot, which set a glass down with a vase at different places.

| Movement from | Same outcome | Falls missed | False alarms |
|---|---|---|---|
| the real run | 10 of 10 | 0 of 2 | 0 |
| CRAM's trial without forces, as in use | 7 of 10 | 0 of 2 | 3 |

The three false alarms have the vase right behind the goal. In CRAM's trial the base jumps to its place and the glass swings up to 8 cm past
the goal, which the real robot did by only 1 cm. An 11th run is left out, since its vase stood beside the table and dropped to the floor at once.

| Time | |
|---|---|
| Vase on a table | about 1 s, or 1.4 s with the second trial |
| Whole apartment kitchen, 133 bodies of which 6 to 8 are copied, besides the hand | 2.1 to 2.7 s |
| Found among the kept trials | 0.1 to 0.2 s |

## Several actions in a row

- `put_outcome_into(world=copy, trial=trial)` puts everything where a trial left it, so that the next action can be tried from there.
- `CarriedOver` is for runs with the whole robot in MuJoCo, one small copy after another. Besides poses and joints, it hands on how hard the
  motors pull and the joints that only MuJoCo has. Without these the glass falls out of the hand, as a test shows.

## What a test with whole actions adds

In [cram-decides-test](../inner-world-plan/cram-decides-test/README.md), CRAM chose every standing place, grasp and place on a shelf, and each choice
got its own small copy with the whole robot in it. That is a test beside this package, not a part of it. What it means for the next step:

- What moved in CRAM's own trial is enough to choose what to copy, for driving, picking up and doors as well.
- If the robot can be stopped by what it hits, whatever is mounted to a copied cupboard has to be copied too, such as its handles.
- CRAM goes on to the next candidate in its order, which is often almost the same one. The reason of a failure should put similar ones last.
- That an action ended without an error does not mean that it reached its goal: this has to be looked at separately.

## What it cannot do

- Only putting down is tried. Picking up, pouring, doors and drawers are not. Doors and drawers near the goal count as fixed.
- The robot moves as recorded and nothing stops it, so it pushes harder than a real one. The thing is held firmly until the hand opens:
  whether the grip is enough belongs to the physics system.
- Nothing breaks and there is no liquid. A cup counts as solid (`is_filled`), so nothing can be put into it. A cupboard of boards stays hollow.
- A result is only as certain as weight and friction are.
- The physics system still uses its own estimate of the weight for its formulas. Only the inner world takes it from the property system.
- In the coordinator and the language model backend it only listens, see "The inner world looks on" in the [coordinator's README](../coordinator-system/README.md).
  `ActionTrialWithForces.join(..., tell=...)` does that: the verdict is told and does not count.

## Try it

```
pip install -e ../knowledge-core -e ../world-agent -e ../physics-system -e ../property-system -e .
python -m pytest test        # about 100 seconds, needs CRAM's HSR demonstration
```
