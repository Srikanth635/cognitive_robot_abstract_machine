# The physics system

It says what will physically happen to a thing, and how much is enough: whether it slips out of the hand, breaks under the fingers, tips
over when something runs into it, lands too hard, or keeps its contents. It is a system of its own beside frames, properties, image schemas
and causes. It needs none of them, and none of them knows it. It builds on the [common core](shared.md) and, for things in the digital
twin, on the [world agent](world_agent.md).

It only gives advice, in newtons and metres per second. Positions and movements stay with Coraplex and Giskard.

```python
from krrood.entity_query_language.factories import entity, not_, variable
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug, Table
from kr_systems.knowledge_systems.physics import KeepsItsContents, PressNeededOf, SlidesWhenPushed
from kr_systems.knowledge_systems.physics import digital_twin  # for things in the digital twin

mug, table = variable(Mug, world.semantic_annotations), variable(Table, world.semantic_annotations)
entity(mug).where(
    SupportedBy(supported=mug.root, supporting=table.root),  # CRAM's own
    KeepsItsContents(thing=mug, speed=0.2),                  # this system
    not_(SlidesWhenPushed(thing=mug, push_height=0.15)),
    PressNeededOf(thing=mug) < 20.0,
)
```

## Is it built like the other systems?

In one respect it is not. In the others a language model says what is so. Here **the laws of mechanics say what happens, and a model only
estimates what nobody has measured**: friction, mass, the inside of a vessel, and how much press or how hard a landing a thing bears. It is
never asked for the outcome.

The reason is the evidence. A calculation was right wherever it could be checked (see below), while the estimates are rough. Asked twice
about 24 things, Haiku 5.5 put the lower end of friction a fifth higher or lower (median), but that of the bearable press and landing speed
1.6 times, and up to 4 times.

So every trait is a range. The answer is yes or no only if it is so over the whole range, and otherwise `not known`. Then
`uncertain_traits` says what is worth measuring.

| What counts most | |
|---|---|
| 1. The digital twin | mass, how full it is, friction and base, as far as it says so |
| 2. What was seen on this very thing | `physics.observe(...)` or `learn_by_acting(...)` |
| 3. What is known of its sort | an estimate that names the model, or what other systems say of its size and weight. It gets wider with what was seen, never narrower |
| 4. A more general kind | a ceramic mug goes by `Mug`: by its class, by its name, and then by the families that the frames know. Always a guess (`is_carried_over`) |
| 5. A model | only if a trait is still missing, and only inside of `asking` |

These are the steps that [every system](shared.md) goes through. `find_out` says which one gave the answer:

```python
found = physics.find_out(thing=mug, property_name="friction_in_hand")
found.value, found.step, found.trust      # a range, "worked out", GUESSED
```

* **Another material:** if a thing is made of something that its more general kind usually is not, only its form is carried over. So a paper cup does
  not bear what a cup bears. Whether a word is a material comes from the other systems or from a note in the digital twin.
* **What cannot be right is left out:** `observe` refuses a friction of 0 or 5 or a negative mass, and the digital twin is not believed in that either. A
  kept estimate that is impossible or damaged counts as not there, so it is asked for again, and the rest of the file stays usable.
* **What one thing is like now**, its weight with contents and how full it is, says nothing of others of its sort.

Everything else is as in the other systems: contracts with fixed checks, asking only inside of `asking`, a file of what was learned,
predicates and values for EQL, `stored` as the domain of variables, and forecasts that are hypotheses until something was seen.

**Why not simply simulate?** MuJoCo needs the same friction and mass that nobody knows, and knows neither breaking nor liquid. A robot run
takes about 40 seconds and a calculation next to nothing. So MuJoCo is the referee: `knowledge_systems/physics/mujoco` tries a forecast out in a small scene
and adds what it saw to its evidence.

## What can be asked

| Question | Meaning |
|---|---|
| `StaysInGrip(thing, press, acceleration, sideways_force)` | friction holds it |
| `BearsPress(thing, press)` | the fingers do it no harm |
| `CanBeHeldSafely(thing)` | some press does both |
| `SlidesWhenPushed(thing, push_height)` | it slides aside and does not tip over |
| `SurvivesLanding(thing, lowering_speed, drop_height)` | putting it down or letting it fall does it no harm |
| `KeepsItsContents(thing, speed)` | nothing spills, however suddenly it reaches that speed or stops |
| `PressNeededOf`, `PressBorneOf` | the least and the most press per finger, in newtons |
| `LandingSpeedBorneOf`, `SpeedWithoutSpillingOf` | the highest speed, in metres per second |
| `GoesWell(forecast)`, `PhysicsOf(thing)` | a stored forecast; all that is known of a thing |

`== False` finds what is not so in any case, `== None` what nobody can tell. The values keep a margin of 1.5, apart from `PressBorneOf`,
which goes by the lower end of its range. At a margin of 1.1 things slid 26 mm in MuJoCo before they were held, and at 1.4 only 4 mm.

```python
physics = PhysicsInWorld(learned_path=Path("learned.json"))
with PhysicsSystem.in_use.only(physics), physics.asking(Claude(client=anthropic.Anthropic()), most=5):
    PressNeededOf(thing=mug)()        # 7.0 newtons for a half full mug, from a live answer
```

24 common words are in `library.json` already, as Haiku 5.5 answered them, unchanged.

## How well it does

It was held against MuJoCo before it came into this package, with friction and mass given, so this tests the laws and not the estimates.

| | |
|---|---|
| 300 random grips and 300 random pushes in small scenes | 596 agree. The 4 others have margins from 0.998 to 1.004 |
| 173 earlier runs with the whole robot that got as far as a grip | All 5 that it says slip were lost. 2 that it says hold were lost too, at margins 1.11 and 1.28. No run was lost at 1.5 or more; 28 stopped early because a movement made no progress or did not finish |
| Speed after a fall, 17 earlier falls of 10 to 800 mm | within 3 % |
| Rise of the liquid in the earlier estimates at 0.4 and 0.8 m/s | 16 and 23 mm, below its upper bound of about 30 and 61 mm. Both come from the same textbook model, so this is no independent test |

### Is a real movement gentler than the formula?

Hardly. The simulated PR2 has its hand at full speed within one tick of 0.05 s. From the recorded movement we worked out how far the
liquid rises in a mug that is 80 % full while it is carried 25 cm sideways:

| Speed | Rise in a narrow and in a wide mug | Room up to the rim | Rise by the formula for one sudden start |
|---|---|---|---|
| 0.05 m/s | 6 and 5 mm | 20 and 22 mm | 4 and 5 mm |
| 0.1 m/s | 8 and 9 mm | 20 and 22 mm | 8 and 9 mm |
| 0.2 m/s | 14 and **30 mm** | 20 and 22 mm | 16 and 18 mm |
| 0.4 m/s | **21** and **47 mm** | 20 and 22 mm | 32 and 37 mm |

So at CRAM's usual 0.4 m/s it would spill, and at the 0.087 m/s that this system allows it does not. Start and stop together gave up to 1.6
times the rise of one sudden start, which is why a margin of 2 is needed. Putting down as a whole takes 1.3 times as long at 0.05 m/s as at
0.4. The liquid itself is still from the textbook, and nobody has poured any.

## What it cannot do

- **Whether something breaks or spills has not been tested.** MuJoCo cannot, so these two rest on a model's estimate and on a textbook
  formula. They need a real robot or a person who measures.
- It never says that something *does* spill, only that nothing will or that it cannot tell. Its bound is for one sudden change of speed; a
  stop right after a start can add up to twice the wave, which a margin of 1.5 does not cover. The coordinator asks with a margin of 2.
- The laws are for one upright thing, held by two fingers that press from opposite sides. It knows no torque in the grip, no handles, no
  stacks and no liquid that shifts the weight while a thing tips.
- Liquid is worked out for a round open vessel. A closed bottle gets the same answer as an open one, unless the model said that it is none.
  `HasOpenTop` says whether the digital twin knows that a thing is open: CRAM's vessels with a rim are, and of others only if somebody noted
  `opening`. The coordinator only asks about liquid if it is.
- Every body in the digital twin weighs 1 kg unless somebody says otherwise, so 1 kg counts as not said. A thing that does weigh exactly
  that is estimated.
- A mass in the digital twin counts as the mass with contents. A density gives a range, from the modelled shape alone up to the shape without
  any hollow in it: CRAM's milk carton has the density of a full one, but may be modelled as thin walls.
- A carton with a closed lid counts as an open vessel if it has a fill level. The world does not say whether it is closed.
- For wide sorts the ranges are wide. A vase of unknown size may weigh 0.2 to 4 kg, so it asks for 74 newtons. The use of that answer is that
  the vase should be weighed or its material noted.

## What the coordinator uses of it

The coordinator asks it through `PhysicsGuard`, see "Fixed bounds from physics" in the [coordinator's README](coordinator.md).
This system does not know the coordinator, and works alone as before.

| When the coordinator decides about | It uses | State |
|---|---|---|
| How fast to put a thing down, and whether it may fall the last bit | `LandingForecast` | connected |
| How far to stay away from what stands around | `PushForecast` | connected |
| How fast to lift and carry an open vessel | `SpillForecast`, with a margin of 2 | connected |
| How strongly to grip | `GripForecast`, `CrushForecast` | connected. Coraplex has no parameter for a press in newtons, so it only has an effect in MuJoCo, as the limit of the hand's motor (`knowledge_systems/physics/mujoco/hand.py`). A hand that holds gently never quite reaches the width that Coraplex closes it to, so CRAM tells its motor to go further and further. It is kept from running ahead, since the hand could not open in time otherwise. `touch_with_pads` lets the simulated fingers touch with a small patch (5 mm, our estimate) instead of points, since points do not keep a thing from turning between them |
| Whether to pick it up with one hand at all | the same two, in the best case | connected |
| What a thing weighs, after the robot has carried it | `physics.observe` | connected where forces are known, which is MuJoCo. `CarriedWeight` works the mass out from how hard the fingers push up while nothing else touches the thing, and it counts for this very thing until the program ends. CRAM's simulation without forces shows no weight, so nothing is learned there. `demos/physics/weigh_while_carrying.py` shows it with one can |
| Whether it slipped or broke in a run | `forecast.compare` | not yet |

## Try it

```
CRAM_ORM_BUILD=never python -m pytest --confcutdir=test/kr_systems_test test/kr_systems_test/test_knowledge_systems/test_physics    # needs no key
```

| Package | |
|---|---|
| `knowledge_systems/physics` | the laws, the question for the model, the system, the predicates |
| `knowledge_systems/physics/digital_twin` | the same for things in the digital twin |
| `knowledge_systems/physics/mujoco` | small scenes that try a forecast out, and how hard a simulated hand presses. `FurnitureThatStaysShut` keeps the drawers and doors of a kitchen from sliding open by themselves, which they do otherwise since MuJoCo takes a cabinet for solid |
