# World agent

Answers questions about CRAM's digital twin as it is now, in one place for all systems. The design and the problems that it resolves are in [World agent: design and expected problems](https://claude.ai/artifact/8Zfziq3sunYoTUKUdaUwEv).

```python
from semantic_digital_twin.reasoning.predicates import SupportedBy
from kr_systems.world.world_agent import FillLevelOf, IsOpen, WorldAgent

world = WorldAgent(world=twin)
before = world.prepare()                 # when a step begins

world.ask(SupportedBy(supported=milk.root, supporting=table.root)).holds   # True

door = variable(Door, twin.semantic_annotations)
world.ask(entity(door).where(IsOpen(part=door))).holds                     # the open doors

fact = world.ask(FillLevelOf(thing=milk), asked_by="properties")
fact.holds, fact.source                                                    # 0.5, noted
```

## How it is asked

* **In EQL, as CRAM is.** A question is a predicate, a function, or a query with any of them. Where CRAM has a predicate, that one is asked. `predicates.py` (furniture and what stands on it), `things.py` (single things) and `places.py` (where they are) only have what CRAM lacks. They read the answer from the world of the objects that they are given, as CRAM's do, so they also work in a query without the agent.
* **By every system in the same way.** The part of a system that is about the twin asks a `WorldFacts` from the common core with these questions; the rest of the system knows neither. A system that is given none, such as when a query has `IsFragile(thing=mug)` in it, gets one with `agent_for(world)`: the newest agent for that world. During a step that is the coordinator's, so all facts of a step are in one place. In a test `GivenFacts` can take its place.
* **Each question is worked out here only.** The coordinator, planner, careful execution and the record of damage ask for what is held, open, upright or in a body, and for room to stand and drive, instead of working it out themselves.
* **About now only.** What moves the robot, watches it move or plans ahead uses CRAM directly.

| Question | Asked with |
|---|---|
| What stands on what? | CRAM's `SupportedBy`, or `StandsOn` for furniture with its shelves |
| How far is it open? | `OpeningOf`, `IsOpen` (from half on, unless the asker says otherwise) |
| Which shut door is before the free places? | `ShutDoorBefore` |
| How full is it? | `FillLevelOf` |
| Is there room for this, and where? | `HasRoomFor`, `FreePlacesOn` |
| Does the whole foot of a thing stand on it, or would it? | `HasWholeFootOn` |
| Which of the places are right of the vase? | `FreePlacesOn(around=vase)`, and CRAM's `RightOf`, `LeftOf`, `InFrontOf`, `Behind` |
| Which arm holds it? | `HeldBy`, which asks `IsInHand` of each arm: Coraplex's `GripperHolds`, or a loose thing that both fingers touch, since in MuJoCo only the fingers hold it |
| Is it upright? | `IsUpright`, `TiltOf` |
| Can it be a hand, and can a hand take it? | `CanAct`, `CanBeTaken` |
| What is it part of? | `ShelvesOf`, `DoorsOf`, `IsHousingOf`, `PartsOf`, `WholesOf`, `HangsFrom`, `AnnotationsOf` |
| How large, heavy and full is it, and which colour has it? | `BoxAround`, `HeightOfTopOf`, `MassOf`, `MassDensityOf`, `MaterialElasticityOf`, `RoomInside`, `ShownColor` |
| What did somebody note of it? | `NamesNotedOf`, `NotedOf`, `NotesOn` |
| On which of these surfaces is it? | `CarrierOf`, `RestsOn` |
| Does one have to open something to get at it? | `StandsOpen`, `IsShutAway` |
| How far beside or below a point is it? | `DistanceBeside`, `GapBelow`, `IsStraightAbove` |
| Which room is it in, and does it move with the robot? | `RoomOf`, `MovesWith` |
| Which grasps of its handle, rim or body does this thing allow? | `GraspsOn`, one of CRAM's `GraspCandidate`s each |
| From where does the hand come? | `ApproachOf`: from above, at a slant, from the side, from below |
| Does it fit between the open fingers? | `WidthBetweenFingers`, `FitsBetweenFingers` |
| Does the open hand have room there, and what is in the way? | `HasRoomForHand`, `InTheWayOfHand` |
| Do the joints of an arm allow this grasp from any place to stand? | `CanReach` |
| Which hands does a robot have, which of them are free, and how far do they open? | `HandsOf`, `IsFree`, `OpeningWidthOf` |
| Does a robot drive, also while its arm moves, and does it have a camera? | `CanDrive`, `DrivesWhileReaching`, `HasCamera` |
| Does a robot see it now, what does a camera have in view, and what hides it? | `IsVisible`, `BodiesInViewOf`, `HiddenBy` |
| Can a robot stand there, and can it drive there? | `CanStandAt`, `HasWayTo` |
| How high does an arm hold something at most, coming from above or from the side? | `HighestReachOf` |
| Does a finger reach into what is in it, or is the hand over its opening? | `ReachesIntoContents`, `ShareOfOpeningCovered` |
| Where was it when an earlier step began, and on what or in which hand? | `PositionBefore`, `CarrierBefore`, each with a `KeptStep` |
| What has changed during a step? | `ChangedDuring` |
| What has changed since the step began? | `HasMovedSince`, `RiseSince`, `FillLevelGainSince`, each with what `prepare()` gave |

## What it takes care of

* **The same answer until something changes that it depends on.** A question that says nothing of this is asked again once the twin has another `Moment`, so when anything has moved.
  What only depends on what there is, such as the size and the parts of a thing or the hands of a robot, is a `StaysWhileThingsMove` and only asked again once the model of the twin changes.
  What can be set without any version that rises, such as a note, a mass or a colour, is a `CanChangeUnnoticed`: it is looked up each time and compared.
  A query follows the strictest of its predicates, and one that reads attributes is asked again whenever something has moved. All answers stay in `world.facts`, also those from before, and can be queried.
* **Asking changes nothing.** The twin works out the surfaces the first time that it samples places, and its version rises. `prepare()` does that when a step begins. Without it, a question about room raises `SurfaceNotPrepared`, and any question that changes the world raises `AskingChangedTheWorld`.
* **The same places each time.** Sampling begins with the seed of the agent, and the random numbers of everybody else go on as before.
* **One world.** A question with an object of another world, such as a copy in which Coraplex tries something, raises `AskedAboutAnotherWorld`. A copy gets an agent of its own.
* **Where a fact is from:** measured, noted by somebody, inferred by CRAM's rules, not seen, or several sources in one query. An error is raised and never becomes "not known".

* **The meshes stay where they are.** `GraspsOn` works with copies of the meshes, because CRAM's `grasp_candidates()` moves the mesh of a part, such as a handle, each time that it is called. All its grasps are on the whole thing, also those at the handle, so that the mug comes along when it is lifted.

```python
grasp = variable(GraspCandidate, domain=GraspsOn(thing=mug, part=GraspedPart.BODY)())
world.ask(entity(grasp).where(HasRoomForHand(grasp=grasp, end_effector=hand), ApproachOf(grasp=grasp) == Approach.FROM_THE_SIDE))
```

* **The shape of a body** has to be changed within `modify_world()`. Otherwise its new size is not noticed before the next change of the model.

## Earlier steps

`begin_step(step=...)` keeps where everything is and what carries it, right before the robot moves. The language model backend calls it for each action in the real world, and not for what Coraplex only tries in a copy. The steps are in `world.steps`, the latest 100 unless the agent is made with another `most_steps`, and only as long as the agent is there.

```python
step = variable(KeptStep, domain=world.steps)
mug = variable(Mug, twin.semantic_annotations)
world.ask(entity(mug).where(CarrierBefore(thing=mug, step=step) == shelf))   # what stood on the shelf
world.ask(ChangedDuring(step=world.steps[-1]))                               # what the last step has changed
```

The coordinator, properties, image schemas and frames ask it. The coordinator's language model can pick from a list of its questions, see "When the model would have to know more" in the README of the coordinator. It does not take questions in words yet.

## Holds on things that stand on open surfaces

Added on 31 December 2026 for the base version of the planner. They count for any thing and any hand, and come from its shape and the size of the open hand.

- **Tall things** are held 7 cm or more above what they stand on, but at least 2 cm below their top, so that the hand has room below it.
- **From above** the hand stays so high that nothing of it gets closer than 5 mm to the bottom of the thing while it closes. Fingers on a linkage
  reach further out while they close, which CRAM's model of the hand tells. Something flat is held with the ends of the fingers then.
- **A world that says of nothing what it is** has its furniture recognised by CRAM's `WorldReasoner` when a step begins. If somebody has named any furniture, nothing is added,
  unless the agent is made with `recognises=WhenToRecognise.ALWAYS`, and what somebody has said always stays. What was recognised has the source `inferred`, since the rules also
  go by the names of bodies (`IsRecognised`). `BodiesWithoutMeaning` lists what is still unknown.
  CRAM's rules raise an error if the world has regions, such as a worked out place to stand on. So a world that comes with regions is left as it is.
- **Every robot is taken as SDT describes it.** One with a mobile base (`HasMobileBase`) can stand anywhere, and one without reaches what is around it.
  For a hand without two fingers CRAM does not tell where it holds something, so what depends on the hand is not known (`NOT_KNOWN`).
- **Something high up** is reached with a hand that leans by 22.5 or 45 degrees if no arm gets straight over it (`CanReach`, `GraspsOn(lean=...)`).
  The hand leans only as far as it has to.
- **Free places** need the whole foot of the thing on the surface (`HasWholeFootOn`), not only its middle.

## Compared with the earlier code of the coordinator

Before the coordinator was moved over, `comparison/with_the_old_code.py` asked both the same questions in the apartment and in the kitchen of the lab. Of 1,597 answers 38 differ, and all 38 are of two sorts (29 December 2026, CRAM at `0d3c8cf`):

* What something is on (32): the earlier sentence for a thing at hand named the parent in the kinematic tree, so `apartment_root`. The agent names the island.
* How full it is, asked with the note (6): the coordinator knew nothing, the agent gives the noted level and says that it is only noted.

A third difference does not occur in the two kitchens, only in the small one of the tests. If one door of two side by side is open, the earlier code said that the shut one is before the places behind the open one too. The agent says that nothing shut is before them.

## Compared with the earlier code of properties, image schemas and frames

`comparison/what_the_systems_read.py` writes down everything that the three read, in both kitchens and eleven states: doors at 0 to 100 %, things noted, the milk in the fridge, tilted and in the hand. Of 77,928 answers 392 differ (29 December 2026):

* Image schemas (99): between 5 and 90 % open they said nothing or that a door does not cover. Now open begins at 50 % (97). What stands on the shelf of the fridge is on the fridge, also if the fridge does not list that shelf (2).
* Frames (249): the material that somebody noted for the properties is known to them too (124, and 22 lists of what is on a surface that contain it). Of several surfaces that are equally near, the highest is named, so the worktop and not one of the drawers under it (103). Before, it was any of them, and another one in the next run.
* Properties (44): the level is 1.0 instead of 1, which is the same number.

The scenes of these kitchens keep the measured level from the properties on purpose (`with_level.py`). Elsewhere it now counts more than a note.

## Tests

```bash
source /opt/cram-env.sh
bash ../cram-env/install_systems.sh ..
pytest                                                # 64 tests, a few seconds

# the first comparison needs the coordinator as it was, from the backup
mkdir -p /tmp/old && tar xzf /mnt/project-files/backups/coordinator-system-2026-12-29-before-world-agent.tgz -C /tmp/old
PYTHONPATH=/tmp/old/coordinator-system/src:$PYTHONPATH python comparison/with_the_old_code.py apartment      # and lab
# for the second one, unpack the backups of the three systems and the old with_level.py there as well, and run it with each code
python comparison/what_the_systems_read.py apartment new.json        # and lab
python comparison/what_the_systems_read.py --compare old.json new.json
basstler code-rules check --all-lines src/kr_systems/world/world_agent/*.py
```
