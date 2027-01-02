# The property system (first version)

It says what is usual of the things in a household: how they look, what shape they have, what they consist of, what they are disposed
to, and what they afford. It is the second of four systems that read the same semantic digital twin (SDT). It does not need the others,
and it only gives advice: whoever carries out an action decides. How it is built, how it asks a model and how it is queried is the same as in the other systems, and
comes from [the common core](shared.md), which has to be installed too.

**What is usual gives way to the world.** An apple is usually red. If the SDT says that this one is green, it is green. What follows
from that is worked out again too: a mug that the world says is made of steel is no longer fragile, and gets hot.

```python
from krrood.entity_query_language.factories import entity, not_, variable
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Apple, Table
from kr_systems.knowledge_systems.properties.digital_twin import ColourOf, IsFragile, WeightOf

apple, table = variable(Apple, world.semantic_annotations), variable(Table, world.semantic_annotations)
entity(apple).where(
    SupportedBy(supported=apple.root, supporting=table.root),  # CRAM's own
    ColourOf(thing=apple) == "green",                          # this system
    not_(IsFragile(thing=apple)),
    WeightOf(thing=apple) < 0.5,
)
```

## What it covers

| | |
|---|---|
| Things | 80 kinds: dishes, bottles, jars, pots, pans and lids, knives, forks and scissors, cloths and towels, bread, fruit and vegetables, and others such as an egg, a lamp or a phone |
| Places | table, countertop, floor, window |
| Liquids, pastes and powders | 25 kinds, such as water, coffee, oil, honey, butter, dough, salt and flour |
| Materials | ceramic, glass, steel, aluminium, plastic, cardboard, paper, wood, wicker, fabric, foam, stone, fruit, vegetable, bread |
| Actions | `PickingUp`, `Placing`, `Pouring`, `Cutting`, `Wiping`, `Navigating`, `Carrying`, `MovingAndPickingUp`, `MovingAndPlacing`; the names of CRAM work too, such as `PickUpAction` and `NavigateAction` |

Other things can be learned.

Fourteen kinds are written out in `things.py`. The others are in `household.json`, in the same terms. What they say came from the frame
generator, which no longer says what things would do or what materials are like: whether something is fragile, burns, stands heat, is
sticky or slippery, stains, melts or boils over is asked here. The two systems do not need each other.

Fourteen more, such as a loaf of bread, a book, a potato and a lid, were asked of Haiku 5.5 once, looked over and written into the same file. Nobody is asked
again, so they are the same in every run. `details("weight").said_by` names the model for them.

A value that was copied from the frames says so with `taken_from`, and names the model too if the frames have it from one. Models are sure of
nearly everything, so what one of them said counts 0.7 times as much as it claims (`Usual.reliance`).

Most of it follows by the rules. A vase is fragile because it is usually made of glass, and one that the world says is made of plastic is
not. Only where the rules would be wrong is it said of the kind itself: a lamp breaks, although most of it is steel.

## Things that nobody has laid down

The list above is only the start. For a salt container or a whisk, Claude can be asked, but only inside of `asking`:

```python
import anthropic
from kr_systems.knowledge_systems.properties import Claude
from kr_systems.knowledge_systems.properties.digital_twin import IsFragile, Properties, use

properties = use(Properties(learned="learned.json"))     # what is learned is kept in this file
salt = variable(SaltContainer, world.semantic_annotations)
with properties.asking(Claude(client=anthropic.Anthropic()), most=10) as asked:    # at most 10 questions
    entity(salt).where(IsFragile(thing=salt)).tolist()
print(asked)                                             # what was asked, learned and refused
```

1. **The order** is always the same: what the SDT says, what is laid down here, what follows by the rules, and the model last. A thing or material
   is asked about once. After that it is known, also outside of `asking` and, with a file, the next time.
2. **Only basic properties are asked for**: sizes, weight, colour, form, material and the like. If the material is not known, that is asked about as
   well. Dispositions and affordances are never asked for. They follow from the answer by the same rules as for a mug.
3. **Every answer is checked**: units and limits, whether a thing can hold or weigh that much at its size and material, and whether it contradicts itself.
   What cannot be right is asked once more and then left out, so it stays "not known".
4. **It stays a hypothesis**: `details("fragile").said_by` names the model, also for what only follows from its words. The model never counts as surer
   than 0.9. `properties.hypotheses` has all of these. `properties.observe(milk, "fill_level", 0.5, source="simulation")` holds an observation against
   what is said, by the world, by a model or here. That changes the `standing`, such as to `disagreed`, and never the value.

What the SDT calls a thing limits what it can be: a `SaltContainer` is a `Container` there, so it can only become a `Vessel`. If a model was asked for the word alone before and took
it for furniture, that does not count for the SDT's `SaltContainer`, and it is asked about again. Parts, doors, walls, people and
`UnknownObject` are never asked about. If the model cannot be reached, everything goes on with the general kind, as before.
A name that differs from a known one by a letter or so counts as misspelled, and is not asked about.

`Claude` uses Haiku 5.5 unless told otherwise, such as `Claude(client=..., model="claude-sonnet-5-6")`. Inside a Claude Code session, give
the client `api_key` and `base_url="https://api.anthropic.com"`, since the session has settings of its own. `Prepared(answers=...)` gives
made-up answers instead. `properties.forget("SaltContainer")` drops what was learned.

**How good it is.** The questions are made for a small model. They have numbered steps, every yes-or-no question has a place of its own in the
answer, and the rules that an answer is checked by are told beforehand. They are the same for every thing, and what is offered comes from the kinds and
materials that are known. With Haiku 5.5, 256 of 258 expectations (such as: a mirror is fragile, a book weighs 150 g to 1.3 kg) held for 19 things that
were not looked at while the questions were changed, asked three times each on 26 December 2026. With the questions from before it were 253, so the gain
there is small and may be chance. For the 16 things that the questions were tried on, it went from 202 to 212 of 213. Claude wrote the expectations beforehand,
so it is no independent test. A question takes 5 to 6 seconds, and 100 of them cost about 10 cents. `api-test/measure.py` does it again.
After the properties got shorter names it was 254 of 258 and 211 of 213, which is no more than what differs from one time to the next.
With cutting, wiping and powders added, and new expectations and things for them, it was 261 of 264 for 26 things asked twice, and 100 of 102 for the others.

## The layers of a thing

| Layer | Examples | Where it is from |
|---|---|---|
| Visual | `colour`, `finish`, `transparent` | our own |
| Geometrical | `length`, `width`, `height`, `grip_width`, `hollow`, `opening`, `flat_top`, `slenderness` | our own |
| Physical | `material`, `weight`, `capacity`, `hard`, `brittle`, `sharp`, `edible`, `conductive`, `flammable`, `heatproof`, `absorbent`, `sticky`, `staining` | our own |
| Dispositions | `graspable`, `fillable`, `supporting`, `cuttable`, `fragile`, `spillable`, `tippable` | Beßler et al. 2020, with our rules |
| Affordances | a mug affords `Pouring` as the target | Beßler et al. 2020 |

Every name is one word or two joined ones, and says what the thing is like when it is `True`:

| Layer | All names |
|---|---|
| Visual | `colour`, `finish`, `transparent` |
| Geometrical | `form`, `length`, `width`, `height`, `slenderness`, `grip_width`, `opening_width`, `has_handle`, `hollow`, `opening`, `flat_top`, `flat_bottom`, `ground_level` |
| Physical | `matter`, `material`, `weight`, `empty_weight`, `density`, `capacity`, `fill_level`, `full`, `movable`, `edible`, `sharp`, `penetrable`, `hard`, `brittle`, `deformable`, `conductive`, `absorbent`, `flammable`, `heatproof`, `meltable`, `foaming`, `permeable`, `sticky`, `slippery`, `staining` |
| Dispositions | `graspable`, `placeable`, `supporting`, `fillable`, `emptiable`, `pourable`, `cuttable`, `cutting`, `backing`, `wipeable`, `wiping`, `drivable`, `blocking`, `fragile`, `spillable`, `crushable`, `rollable`, `tippable`, `heatable`, `wounding`, `soakable` |

`conductive` is about heat, `foaming` about boiling over, and `opening` is the side on which one can get at the inside. `things.py` has a line on each that needs one.
Files with answers learned under the longer names of before can still be read.

**Sizes and weights mean what they mean in the frame generator**, although neither system knows the other:

* `width` is the shorter side across, without a handle, and `length` the longest one, with a handle. Up to 26 December 2026 the longer side was called `width` here
  and the shorter one `depth`. Asking for `depth` tells so. A query with `width` from before now asks about the other side.
* `weight` is what one lifts, so with whatever is in it, as the SDT has it. `empty_weight` is there for vessels only, and is what is usual of them. If the world says
  how full a mug is, its weight follows from both, and what is in it is taken to weigh as much as water. If nobody has said, `weight` is that of an empty one, at half
  the confidence, and `weight.high` is that of a full one.
* `full` is only known if the world says how full something is. From 90% on it is `True`: `not_(IsFull(thing=mug))`.

A full mug still is `fillable`, since that is a disposition and does not go away. The advice tells that it cannot be realised now: "it is full already" for what is poured
into, and "there is nothing in it" for what is poured from. `Matches` and `Affords` are about dispositions only, and do not look at that.

Each layer follows from the ones before it. For example, *fragile* takes that something is solid, can be carried and is brittle, and
*brittle* follows from the material.

Every property says where it comes from, how sure it is, and why:

```python
>>> properties.of("Mug").details("fragile")
Mug.fragile: True (derived, 0.84, it is solid, it can be carried, it is brittle (it is usually made of ceramic))
>>> Mug(name="mug_3", material="steel").details("fragile")
mug_3.fragile: False (derived, 0.99, it is not brittle (it is made of steel))
```

The origin is `world`, `derived`, `assumed` (written down here by hand) or `suggested` (said by a language model, see below). What the world
says always comes first.

## What is from the paper, and what is not

Beßler et al., *A Formal Model of Affordances for Flexible Robotic Task Execution* (ECAI 2020). From it are:

* A disposition belongs to one object, its bearer, whether it ever shows or not. It is realised when the bearer meets a trigger.
* An affordance describes a disposition. It defines one task, and the roles that bearer and trigger play in it.
* Two things match for a task if both have a disposition for it and each fits the role of the other's trigger (`Matches`). What the robot is
  able to do is left out.
* The general classes `Blockage`, `Alteration`, `Connectivity`, `Linkage`, `Support`, `Containment` and `Insertion`.

Ours are the 21 special dispositions below these, the rules that find them, the `Hazard` class for what can go wrong with its
words of care, the numbers for how sure something is, and the first three layers.

## Queries

### About things in a world

Every property can be asked for in the forms that CRAM's own predicates have. The thing is an annotation of the SDT, so nothing has to be
looked up first:

| | CRAM | This system |
|---|---|---|
| Yes or no | `IsPartOfARobot(body=grip)` | `IsFragile(thing=mug)`, `IsHeatable(thing=mug)`, `HasAHandle(thing=mug)` |
| A value | `NamedContainerKind(body=container) == kind` | `MaterialOf(thing=mug) == "ceramic"`, `WeightOf(thing=mug) < 0.5` |
| Between two | `SupportedBy(supported=mug.root, supporting=table.root)` | `Matches(one=mug, other=table, action=Placing)`, `Affords(thing=mug, action=Pouring)`, `CanHarm(action=PickingUp, thing=mug)` |

* **The names** are `Is` and the property for yes or no, and the property and `Of` for a value: `sticky` is `IsSticky`, `grip_width` is
  `GripWidthOf`. Some are different: `HasAHandle`, `HasAFlatTop`, `HasAFlatBottom` and `AffordsGrasping`, since `HasHandle` and `IsGraspable`
  are already classes of the SDT, and `ServesCutting`, `ServesWiping` and `ServesAsBase`, since `IsCutting` would sound like something going on. The classes are made from the attributes of `Thing`, so a new property has one at once.
* **`not_` is that of CRAM**: `not_(IsFragile(thing=mug))` finds everything that is not known to be fragile, so also what nobody knows
  about. Where that matters, `IsFragile(thing=mug) == False` finds only what is known not to be, and `== None` finds what is not known.
* **A class of the SDT is a kind too**: `IsA(thing=mug, kind=Mug)` is what `isinstance` says of the annotation. Every word for a material finds it, so
  `MaterialOf(thing=mug) == "porcelain"` finds what is ceramic.
* **What they go by** is a `Properties()` that is made when it is first needed. For one of your own, such as one with a file of learned things, say
  `use(properties)` once. Inside of `properties.asking(...)` they always go by that one.
* A query that is evaluated later goes by what is in use then, and by the world as it is then.

`properties.of(mug).fragile` still works, in a query and outside of one. Outside of a query a predicate is called to get its answer:
`WeightOf(thing=mug)()`.

### About what is usual

These are written and work as in CRAM too, and as in the frame generator: `properties.stored` is the domain of a variable, as
`world.semantic_annotations` and `frames.stored` are.

```python
from kr_systems.knowledge_systems.properties import *

properties = Properties()
vessel, thing = variable(Vessel, properties.stored), variable(Thing, properties.stored)
action, other = variable(Action, properties.stored), variable(Thing, properties.stored)

entity(vessel).where(vessel.weight != None, vessel.weight < 0.1)                  # Bottle, MilkCarton, PaperCup, ...
entity(thing).where(IsFragile(thing=thing))                                       # Mug, Glass, Bowl, Plate, Egg, ...
entity(thing).where(thing.weight == None)                                         # not known, or makes no sense
set_of(thing, other).where(Matches(one=thing, other=other, action=Placing))       # what can be put on what
set_of(action, thing).where(CanHarm(action=action, thing=thing, because="tippable"))
entity(thing).where(HasDisposition(thing=thing, disposition=Containment))
```

| Frame generator | Property system |
|---|---|
| `Frames()`, `frames.stored`, `frames.kind("Mug")` | `Properties()`, `properties.stored`, `properties.kind("Mug")` |
| `frames.frame(mug).fragile` | `IsFragile(thing=mug)`, or `properties.of(mug).fragile` |
| `cup.usual("weight").confidence` | `mug.details("weight").confidence` |
| `things()`, `actions()` | `things()`, `actions()`, also `dispositions()`, `affordances()`, `all_properties()`, `materials()` |
| `IsA`, `Involves`, `Causes`, ... | `IsA`, `Affords`, `Matches`, `HasDisposition`, `CanHarm` |

One difference: `frames.frame(mug)` gives what is usual of mugs, while `properties.of(mug)` gives what is known of *this* mug, the world
included.

For everything in a world at once, use `here = properties.in_world(world)` and `variable(Thing, here.stored)`. `thing.annotation` leads back to
the object in the world.

## Actions and advice

An action says what each role needs (`needs`), what it changes (`changes`) and what can go wrong because of which disposition (`dangers`).
It says nothing about the order of steps or how a hand moves, since that belongs to other systems.

The actions and their roles have the same names as in the frame generator:

| Action | Roles in both | Only here |
|---|---|---|
| `PickingUp` | `target` | |
| `Placing` | `target`, `destination` | |
| `Pouring` | `substance`, `source`, `target` | |
| `Cutting` | `target`, `tool`, `base` | |
| `Wiping` | `target`, `tool` | |
| `Navigating` | `target`, what one goes to | `ground`, `obstacle`, and `item`, what is carried along |
| `Carrying` | `target`, `destination` | `ground`, `obstacle` |
| `MovingAndPickingUp`, `MovingAndPlacing` | not there: a step that is missing, such as going to the target, is filled in by the frames | `target`, `destination`, `ground`, `obstacle` |

`hand` and `agent` stand for whoever acts, which is the `robot` there. The names from before still work: `MovingAround`, and `item` for the `target` of
picking up and placing.

```python
>>> properties.advice("MoveAndPlaceAction", target=mug, destination=table)
```

gives a list of `Advice`: what does not suit its role, what to be careful about, and measures that are good to know. Care is given in
words, such as `gently` or `upright`, and never in newtons or degrees. If nobody can say whether a thing is fragile or the like, such as a mug of bamboo, the
advice says that as `About.NOT_KNOWN`. So if it says nothing of a danger, there is none that is known.

## What is read from the world

`knowledge_systems/properties/digital_twin` asks the [world agent](world_agent.md), with `asked_by="properties"`, and puts the answers in its own words.

| In the SDT | Here |
|---|---|
| the size of the body | `length`, `width`, `height`; for tables and the like the height of the top above z = 0 |
| the colour of its shapes | `colour`, as a word |
| `mass_density`, the mass of the body, a handle, the fill level | `density`, `weight`, `has_handle`, `fill_level` |
| `material_elasticity`, if it is that of steel, glass or paperboard in the SDT | `material` |
| any annotation of the same body with a field of the same name, such as `SeenProperties(material="steel")` | that property |

* A body that the SDT calls after a substance, such as `Milk` or `Salt`, is taken for what that is usually kept in: a milk carton or a shaker. `thing.contents` is the substance.
  It is both for `IsA`, and for pouring it is the source as well as the substance. The class `Milk` itself still stands for the substance.
* What the SDT says of this very thing counts first: its size, colour, mass, fill level, and a density or elasticity that somebody gave it. Then comes what was noted,
  such as `SeenProperties(material="steel")`, and then the density and elasticity that every such annotation has from the start. So a wine bottle is of glass, as the SDT says of
  all of them, unless it was noted that this one is of steel. What is laid down here comes last.
* The density of a vessel is not used, since in the SDT that can be about the vessel, as for a wine bottle, or about what is in it, as for a milk carton.
* A note that cannot be right is left out, and the rest still counts: a weight of -1 or of 2000 kg does not count, and neither do a fill level of 90
  or `fragile="yes"`. The weight that is noted of a vessel is that of the empty one.
* The SDT has no place for the material yet, so `SeenProperties` adds one, without changing CRAM.
* Every shape in the SDT is plain white until somebody gives it a colour, so plain white counts as not said. For a thing that is
  really white, use `SeenProperties(colour="white")`.
* The colours of textures in mesh files are not read yet.
* The world is never changed.

## What to know before relying on it

* The numbers are estimates written down by hand, and not measured. How sure they are is an estimate too.
* What the world says counts as certain in the confidence. Its `trust` is `SIMULATED`, and only an observation with `is_simulation=False` is `SEEN`. What follows from other
  properties is trusted no more than the weakest of them, and what was learned of a sort that a model chose is a guess.
* A thing of a kind that is not listed and was not learned gets the closest general one, such as `Vessel` for a salt container. Anything else that the SDT says can be
  grasped is an `Item`, such as a can of tuna. The rest is `NOT_KNOWN`, and the advice says what nobody knows of it.
* What a model says is only an estimate too, and can differ from one time to the next.
* The rules take one main material for a whole thing. A plastic kettle therefore does not count as something that gets hot.
* What can be cut follows from whether a kitchen knife goes through it without much force. How to cut it, and how strong a hand has to be, is not said.
* Whether something fits in or on something else by its size is not checked.

## Run it

```bash
source /opt/cram-env.sh               # or any Python 3.12 with CRAM
bash ../cram-env/install_systems.sh ..
python examples/usual.py              # needs only KRROOD and the core
python examples/in_a_world.py         # needs the SDT
python examples/unknown_things.py     # needs the SDT, anthropic and a key in CRAM_CLAUDE_API_KEY
python -m pytest                      # needs anthropic, but no key
```

## Where things are

| | |
|---|---|
| `knowledge_systems/properties/things.py` | the kinds of things. To add one, write a class and add it to `LAID_OUT` |
| `knowledge_systems/properties/materials.py` | what things are made of |
| `knowledge_systems/properties/dispositions.py` | the model of the paper, the dispositions and their rules |
| `knowledge_systems/properties/actions.py`, `advice.py` | the actions, and the advice for them |
| `knowledge_systems/properties/deriving.py` | what follows from what, and that the world comes first |
| `knowledge_systems/properties/learning.py` | the questions to a model, and the checks of its answers |
| `knowledge_systems/properties/models.py` | Claude, and prepared answers, both from the core |
| `knowledge_systems/properties/asking.py`, `verbs.py` | `Properties`, and the predicates between two |
| `knowledge_systems/properties/predicates.py` | the predicates for each property, and `predicates.pyi` for editors |
| `knowledge_systems/properties/digital_twin/` | the bridge to the semantic digital twin |
