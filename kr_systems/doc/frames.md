# Frames

A provider of stereotypical background knowledge, in the form of Minsky frames. It is given an instruction, a scenario
or an event, or nothing but the world as somebody else believes it to be. It answers with the frames that belong to it: the
kitchen, the things, the actions, what usually comes before and after them, and the end that is wished for. The frames share their
fillers, and every slot that nobody said anything about has a default that gives way to what is observed.

```python
from kr_systems.knowledge_systems.frames import Beliefs, FrameGenerator, KnowledgeBase, household

generator = FrameGenerator(knowledge=KnowledgeBase(describer=household()))
understanding = generator.understand("pour the milk into the bowl", Beliefs.from_data(world))
print(understanding.representation())  # the frames; .to_data() gives them as JSON
print(understanding.network())  # the same with everything else that is in view
generator.recognise(Beliefs.from_data(world)).representation()  # without an instruction: a frame for everything there is
understanding.ground("Bowl", "bowl_5")  # if another bowl was meant
```

How it is built, how it asks a model and how it is queried is the same as in the other systems, and comes from
[the common core](shared.md), which has to be installed too. What a model said is a hypothesis and stays one: `Frames().hypotheses` has all of
these, with `said_by`, what was observed of them (`evidence`) and what that says (`standing`).

## What it does, and what it leaves to others

| It says | It does not say |
|---|---|
| that milk is usually in a carton, on the countertop, and that the carton has a cap | which gripper pose to take |
| that a bowl usually holds 500 ml, that a cup weighs 300 g, and between what limits that lies | forces, angles, speeds, or anything calculated |
| that pouring expects something in the source and the source in the hand, and what is different afterwards | whether, when and how to carry it out |
| that picking up is what usually brings a thing into the hand | which actions to take in which order, or what to do when an attempt failed |
| that pouring usually consists of holding, tilting and setting upright, and of what | how a body has to move for that |
| that a glass usually breaks if it falls | how to recover from it |

**What can be done with a thing, and what it tends to do** (its affordances and dispositions) are not in here either. They are left to a
separate model that reads the same semantic digital twin and gives its own representation of it. Neither model needs the other. Both
call things by the names that the digital twin has for them, so that what they say of one thing can be put side by side. What a thing is
for (`serves`) and what is usual of it, such as that milk goes off, are slots of its own frame, as in Minsky's paper.

Whoever acts, such as CRAM's plan executive, reads the frames before or while it acts, and decides by itself. It can come back at any
time with a new world or an event and gets the frames for that. Nothing in here plans, puts actions in an order, waits for an
outcome or explains a failure. The numbers are typical measures only: sizes, weights, how much fits in, usual amounts, times and temperatures. A
description that gives a force, an angle or a speed is refused, whoever wrote it.

## Run it

`knowledge_systems/frames` needs Python 3.12 and three packages of KRROOD that `pip` gets from PyPI: its query language, its actions, and `krrood-ontomatic`, which the
other two import. It needs nothing else of CRAM, and a test checks that nothing else is loaded.

```bash
pip install -e ../knowledge-core -e .
# without --world it assumes an ordinary kitchen
python -m kr_systems.knowledge_systems.frames "pour the milk into the bowl"
python -m kr_systems.knowledge_systems.frames --world example_world.json "the cup fell off the table"
python -m kr_systems.knowledge_systems.frames "the table is dirty. two people want breakfast" --json
# nothing is said: what is going on in this room?
python -m kr_systems.knowledge_systems.frames --world example_morning.json --as world
# everything in view as one network of frames
python -m kr_systems.knowledge_systems.frames --world example_world.json --as world --network
# keeping what was learned (.json, or .db for a database), and asking what is known and where it comes from
python -m kr_systems.knowledge_systems.frames --store learned.db --explain Pouring "pour the milk into the bowl"
python -m kr_systems.knowledge_systems.frames --store learned.db --find "Vessel where width < 80" --history --look-after
# what a person should look at, because it is unlike similar things
python -m kr_systems.knowledge_systems.frames --store learned.db --doubts
# Claude is asked for what is in no list (needs `pip install -e ".[claude]"` and ANTHROPIC_API_KEY)
python -m kr_systems.knowledge_systems.frames --describer claude --reader both --store learned.db --log calls.jsonl "polish the samovar"
```

`example_pour.txt`, `example_table.txt`, `example_fall.txt` and `example_breakfast.txt` show whole answers.

`knowledge_systems/frames/digital_twin` and its tests also need the rest of KRROOD and the semantic digital twin from a clone of CRAM (tried with commit `2907c671` of 23
December 2026):

```bash
git clone --depth 1 https://github.com/cram2/cognitive_robot_abstract_machine cram
pip install $(for p in cram/krrood/krrood-* cram/krrood cram/domain_models/* cram/physics_simulators \
    cram/semantic_digital_twin; do [ -f $p/pyproject.toml ] && echo "-e $p"; done)
pip install -e ../knowledge-core -e ".[test]"
pytest
```

## What a frame looks like

A frame is a dataclass, *is-a* is inheritance, slots are typed fields, and expectations are methods.

```python
@dataclass(kw_only=True, eq=False)
class Cup(Vessel, HasStackedState):  # Cup < Vessel < Item < Entity, and a state that applies to it
    """A small vessel with a handle, for hot drinks."""

    location: Surface | None = slot(Shelf, 0.6)  # typical value, confidence
    capacity: Volume | None = slot(250, 0.5, unit="ml", span=(150, 350))
    colour: Colour | None = word("white", 0.45, blue=0.1)


@dataclass(kw_only=True, eq=False)
class PickingUp(Action):
    target: Item

    @expects
    def target_is_found(self) -> bool:
        """the target is where it is believed to be"""
        return self.target.present

    @target_is_found.otherwise
    def search(self) -> Action:  # what usually brings that about
        return Searching(robot=self.robot, target=self.target)
```

An action that nobody wrote a class for is described as data, by hand (`writing/example_actions.json`) or by a language model:
its roles, typical amounts, what it expects, the steps it usually consists of, and its frames before and after. It becomes a class
like the others. Things, rooms, events, situations, stories, table settings and states of a room are described in the same way.

**Everything in a frame is an object**, and words for people are only a comment beside it:

| | written as | is |
|---|---|---|
| a condition | `target.weight <= robot.payload` | a `Comparison` of two `SlotOf` (`frame_classes/expressions.py`) |
| the frames before and after | `target.clean`: `False`, then `True` | an `Aspect` for each slot, and a `Change` where they differ |
| a step | `Tilting(target=source, over=target)` | a `Step`: an action or movement, who plays its roles, until when, and whether it repeats |
| a number | `0.3`, unit `kg`, 0.15 to 0.7 | `Mass(0.3, low=0.15, high=0.7)` (`frame_classes/values.py`) |
| a word from a list | `white` | `Colour.WHITE`; also for form, finish, texture and the side on which something is open |
| a word that has a frame | `glass`, `carton` | a word that leads to the frames `GlassMaterial` and `Carton` |

A `Mass` is a number, so `cup.weight < 0.5` compares kilograms, and `cup.weight.high < 1` asks for the upper end of what is usual. Two quantities
of different sorts cannot be compared, `Duration(2, unit="min") < Duration(1, unit="days")` can, and `.si` gives metres, kilograms and kelvin as the
digital twin has them. Files, language models and callers still use the plain number or word. A new frame has to choose its words from the lists. What
somebody *sees* is never refused: a lilac cup is lilac.

**States only where they make sense.** Which states apply to a thing is said by small classes that are added to it (`frame_classes/applicable_states.py`), like `HasDoors` in
the digital twin: `class Apple(Item, HasCutState, HasPeeledState, …)`, or `"applicable_states": ["HasOpenState"]` in a description. Only such a thing has the slot `open`.
The classes are called like their states, and say nothing about what a robot can do with the thing: that a jar is open or closed is in here, whether somebody can
open it now is not. Files that were saved with the former names, such as `Openable`, still load.
Being held, hot, wet, covered, moved or broken can happen to anything. If somebody cuts a cup all the same, the answer has the slot for that cup, and what
is told or asked about a kind is remembered for the kind (`learned_applicable_states`). Claude chose the 23 states and what they apply to, so they are worth a look.

A step is an action with a frame of its own, such as `Pouring`, or one of 27 movements, such as `Tilting` (`frame_classes/movements.py`). These are names with
a meaning and say nothing about how a body moves. Claude put the steps of the library, which were sentences before, into this form, and went through them one by one afterwards. Tests check that all of them
refer to something that exists. A few have no action of their own and are words only, such as "see that the target is closed". No person has gone through them yet.

## What goes in and what comes out

**In: an input.** `InstructionInput`, `ScenarioInput` (how things are, or what is wanted), `EventInput` (what just happened) or
`WorldInput` (nothing is said). A mere text will do as well: which of them it is, is then worked out from how it is put.

An `ActionInput` has no words in it: it names an action, what is settled about its roles, and perhaps the candidates for the others.
What is usual then says who plays the open ones, and `choices` in the answer lists all candidates with what speaks for or against them.

**In: the believed world** (`Beliefs`), if there is one: the surfaces, what is on them, where the robot is, what it holds and who is
there, under the caller's own names. What is not in there appears as a default or as unknown.

**Out: a `Representation`**, which is plain data:

| Part | What it says |
|---|---|
| `frames` | every frame with its lineage, who wrote it, its slots, and which entity of the world it is |
| a slot's `status` | `observed`, `stated`, `inferred` (an action would have done it), `default` with a confidence, `given`, `wanted`, `open` (any that fits) or `unknown` |
| `steps` of an action | what it usually consists of, in order: smaller actions or movements, what plays their roles, and until when |
| `expectations` | whether each holds, which action usually brings it about, and which defaults that rests on |
| `starts_as`, `ends_as`, `changes` | the frame before and the frame after an action or event, and what differs |
| `goals`, `goal_fits` | what is wanted, and what of it is so already |
| `going_on` | the situation that was recognised, why, and what else it might be |
| `may_be` | what an event may have done as well, and how likely that is |
| `questions` | what could not be decided |
| `choices` | for roles that were left open, who usually plays them, who could, and whether that settles it |
| `words` | which words were taken for which frame, how, and how sure that is |
| `assumptions`, `remarks`, `new` | what was not said, what is unusual or was left out, and which frames are new |

If an input cannot be understood, the answer has a `problem` and no goals.

**An end state** such as a table set for breakfast is a frame too: what belongs where, which of it is there, and which action usually
brings a thing to its place. How to get from here to there is not in it.

## How a word finds its frame

The scope is a household: its rooms, things, activities, and handling things in them. What the digital twin itself calls something always
comes first. After that a word is looked up in this order, and the first that succeeds counts (`knowledge/wording.py`):

| Step | Example | Confidence |
|---|---|---|
| a frame of that name | cup | 1 |
| another word for one | refrigerator is a `Fridge` | 0.95 |
| a frame with attributes | dirty plate is a `Plate` that is not clean | 0.95 |
| one slip in the spelling | refridgerator | 0.6 |
| a language model, if there is one: is it another name for a known frame, or else, what is its frame? | samovar | 0.8, or that of the new frame |
| a more general frame that the name mentions | fish knife is a `Knife` | 0.7 |

A substance stands for what it is kept in if it has to be held, so milk is a `MilkCarton` (0.8). The confidences are estimates of ours. Whatever
was not found by its own name is listed in `words` of the answer, with what it was taken for and why. An action that nobody can describe still gets
a frame if its thing is known, but it only says who takes part, and a remark says so.

**What it does not know, it says.** A guess that is wrong does more harm than no answer:

* If neither the action nor the thing is known, or nobody said what an action is about, the answer is a `problem`.
* Where the action is known and the thing is not, there is a frame for the action, and a remark that what is usual may not suit this thing.
* Some words are no things, such as *everything* or *another*, and some words mean a frame only with certain actions (`no_things` and `only_of` in
  `knowledge/words.json`). They are not taken for the frame that sounds most like them.
* If one of several sentences is not understood, it is left out and a remark says which one. The others are answered.
* Words that say more than the frames can hold are usually named in a remark. The cases known to go wrong are under Limits.

There is no vector search. On 60 words that were not in the lists, the lists and the spelling got 24 right and 5 wrong. With embeddings on top
(potion-base-8M and bge-small) it was at best 21 right and 11 wrong, or 16 and 12. The wrong ones look as good as the right ones, and the missing words are now in
the lists.

## Where the knowledge comes from

* **Written by hand:** the classes in `frame_classes/`, and in `writing/` a library of 217 things, places, substances and parts, and 83 actions of a household. It
  is asked before any language model. It has frames for general sorts of things and none for a brand or a single product: a `TunaCan` or a `MustardBottle` in the
  digital twin, in what a camera says or in an older file leads to `Can` or `Bottle` (`knowledge/specific.py`). Ordinary words for a sort of
  container, such as milk carton, are frames, since such things are kept and handled in a way of their own.
* **How far the values can be trusted:** they are estimates from general knowledge. The weights and sizes that BEHAVIOR-1K has as well were compared with it, and
  those that were clearly off were corrected. Usual places, confidences and purposes were not checked against anything.
* **Described by a language model:** a frame that is in no list is asked for once, checked, and kept. An answer that breaks the agreed
  form, contradicts what is known or is impossible goes back with what is wrong with it.
* **Added to the library by a language model:** `writing/model_things.json` holds 26 things and substances that the library lacked, such as mustard
  and a carafe, where cereal, milk and salt are kept, the second-best places of 138 things and
  the second-best vessels of 44 substances. Claude Sonnet said so as a helper
  in the Claude app and not through the API: it was given the questions of this package, several at a time, and 8 of its 227 answers went
  back to it once with what was wrong. Nobody has checked them since. Frames show them with the origin `model`, they never replace what a
  person wrote, and if the file is deleted nothing of them is left.
* **Taken from CRAM:** `knowledge_systems/frames/digital_twin` asks the [world agent](world_agent.md) and gives the answers as `Beliefs`, and its annotation classes as starting frames. Nothing
  in CRAM is changed, and `knowledge_systems/frames` does not know that there is a CRAM. Everything goes by its full name in the twin, prefix included, and by the id of its body as
  well if two share that. `WorldReader.find(name)` leads back from a name in an answer to the annotation. It has been tried on CRAM's own `KitchenEnvironment`.
* **Named after what is in it:** CRAM has annotations such as `Milk`, `Salt` and `Cereal` for bodies. A substance cannot be picked up, so such a body is taken for what the substance is
  usually kept in, a carton, a shaker or a box, and that is said as a remark. What is in it is remembered: "the cereal" is the box that was named after it and no other box, it can be
  poured from, and it goes where cereal is kept. In a query, such a body is that container as well, and still
  counts as milk and a drink, and `contents` is what is in it.
* **Family of an unknown thing:** if the digital twin has a more general class for it, that is its family: a `Screwdriver` is a `Tool` and an `Armchair` a `Chair`. Only without one it goes
  by what it looks like. Then `has_guessed_family` is true, and what it takes over from that family counts as a hypothesis with the trust `GUESSED`.
* **One answer for one thing:** a query takes an annotation without a frame of its own for the same thing as the generator does, such as a `Pencil` for a `Pen`. A class of annotations without a
  frame, such as `Tool`, is no error in a query: for something in a world, `IsA` then says what `isinstance` does.
* **What was met first makes no difference:** `household_knowledge()` starts with all of the library, and `household_knowledge(path)` with that and what was learned before. A
  thing with an annotation is in the family that the digital twin says, whatever the library says: a `Fridge` is a `Cabinet`. The library may only name a closer family
  within that, or a substance such as milk. A guess that was saved earlier gives way to both when the file is read.
* **Seen:** sizes, weights and places of things that were observed change the defaults, first for that kitchen, and for all of them once
  several kitchens agree. What a person says is not outvoted, but asked about again if it is contradicted often.

A new frame is *provisional* until it has fitted what was seen a few times. `--explain Cup.location` shows where a value comes from,
and `--history` every change. `--look-after` merges frames that say the same, and splits those that cover two cases.

### Families

Every frame hangs under the closest family there is and says only how it differs from that, so a question about a family finds its members and
what is said of the family has to be corrected in one place. In short:

```text
Item       Vessel (StorageVessel: Bottle, Jar, Carton, Can, ...; Cookware; UtilityVessel; Cup; Glass; Bowl; Jug), Food (Fruit, Vegetable,
           BakedGoods, Meat, PreparedMeal), Cutlery, KitchenUtensil, DryContainer (Bag, Basket, Box), CleaningTool, ElectricDevice, Textile,
           Disposable, Plant, ReadingMatter, PersonalItem, Tray, Lid
Surface    Furniture (Table, Shelf, Cabinet, ...), LargeAppliance, Fixture (Countertop, Sink, ...), Receptacle
Substance  Liquid (Drink, LiquidIngredient, Soup, Sauce), DryFood, Seasoning (Spice, Condiment), Spread, CleaningAgent
```

```python
entity(thing).where(thing.is_a("StorageVessel"), thing.belongs_in("Fridge"))
entity(thing).where(thing.is_a("ElectricDevice"), thing.weight != None, thing.weight > 2)
```

`knowledge/placing.py` holds every new frame to this, whether a person or a language model describes it, also one that a query asked for:

* its name (a `BeerBottle`), another word for it (a colander is a strainer) or the noun of its description must not point to a closer family,
* nothing hangs right under a very general kind such as `Item` or `Vessel` if one of the families there fits, and a missing family is described with it,
* what only repeats the family is left out.

Whoever has a reason to put it elsewhere gives it as `why_here`, and it is kept: a wooden spoon is no cutlery. A model gets what is wrong back, together with the
families to choose from. The rules look at words, not at whether a reason is a good one. What is only guessed from a name or from an annotation of CRAM is not refused.
`test/test_placing.py` fails if an entry of the library is misplaced.

**Checking facts.** What a model says of a frame is held against what is known already, before anything rests on it (`knowledge/examining.py`): whether it is possible
at all, whether its closest relatives have something like it, whether it goes with its material and its form, and whether its proportions are those of
other things of that form. What is odd is not used, and the value of the family counts instead. What is only a little odd is used and marked. If there is a model, it
is asked again about both, and somebody is asked to object. Only what people wrote or observed is compared with, so that one false fact never speaks for the next.

`--doubts` lists both, together with whatever in the library stands out, and `IsDoubtful` finds the same in a query. To stand out is no mistake: a banana
is longer than other fruit. Once a person has said that a value is right, or it was observed, it is not on the list any more. The thresholds are in `knowledge/settings.py`.

**What is of use for an action.** The `kind` of a role says what can play it at all, and its `fits` which families people really take: any vessel can hold an egg, but one fries in
a pan or a pot. Where an action changes a state that only some things have, that says it, so that only what is cut or whole can be cut. This is advice (`knowledge/suitability.py`):
things of other families are no candidates for an open role, but what somebody asks for is not refused, only remarked on. A few roles, such as what is pushed, are open to
everything on purpose, and a test names them.

**Asking a model.** All questions are `Contract`s: who the model is to be, the rules, the background, the form of the answer, how it is read
and what is checked. The same question is put up to three times (`--voices`), and what matters is put to the vote. That is so for queries inside of `frames.asking(model)` as well, unless the model is wrapped in `Agreeing(model=model, voices=1)`. The two questions that everything else builds on (what kind of thing, who takes part) and the one for the steps may be put twice more. `--answers` keeps the answers
in a file, so that a run can be repeated without a key. Claude Haiku 5.5 is asked unless `--model` names another one.

## How this relates to Minsky

After [A Framework for Representing Knowledge](https://web.mit.edu/dxh/www/marvin/web.media.mit.edu/~minsky/papers/Frames/frames.html) (1974).

| Minsky | Here |
|---|---|
| A frame is selected, and its terminals ask to be filled | the answer lists what is `unknown`, and which expectations rest on a default |
| The top levels are fixed, and say what is always true | the class, such as that a bottle is a vessel, and the facts in `frame_classes/fixed.py` |
| Procedures are attached to frames, and run when a value is needed, when something is added or when a frame fails | `frame_classes/attached.py`, carried out by `knowledge/procedures.py` |
| Defaults are attached loosely | every default has a confidence and gives way to anything observed or stated |
| Terminals are filled by smaller sub-frames | parts, such as the cap of a carton |
| A system of frames shares its terminals | all frames of an answer share one instance for each thing |
| One enters a room with a frame for such rooms | `Kitchen`, `DiningRoom`, ..., matched against the surfaces that are there |
| Frames before and after an action are compared to see what changed | `BeforePouring`, `AfterPouring` |
| Purposes and functions can be terminals of a thing | `serves`, such as drinking for a cup |
| Different views of an object are frames that share terminals | `SideView` in `frame_classes/sides.py` |
| A situation is recognised from clues, and another frame is tried if it fits badly | `going_on`, with what was tried |
| Matching, excuses, a similarity network | `knowledge/matching.py`, `excusing.py`, `similarity.py` |
| If nothing fits, the nearest frame is adapted and remembered | `knowledge/adapting.py` |
| Skeleton forms for typical stories | `Breakfast`, `Mishap` |
| Questions to ask, and advice on what is mixed up | `Enquiry` and `Advice` in `frame_classes/hints.py` |

Frames for materials, for the robot, for persons and for states of a room are ours, made in the same way. Class inheritance, numeric confidences and learning by averaging are not in his paper.

`STATUS.md` says where this version stands, what is open, and how to test it with a real model.

## Where things are

The folders of `knowledge_systems/frames` build on each other in this order, and a test checks that none uses a later one:

| Folder | What is in it |
|---|---|
| `frame_classes` | the frames themselves, their slots, expectations, and frames before and after |
| `boundary` | what goes in and what comes out |
| `language` | how a language model is asked |
| `knowledge` | the knowledge base: what is so in general, how it is checked, learned, explained and saved |
| `writing` | the household library and examples written by hand, and the questions that get new frames from a model |
| `reading` | from a text to requests, wishes, facts and events |
| `mind` | one input at a time: which thing is meant, and the picture that is given back |
| `asking` | everything that is known, for KRROOD's query language |

On top is `generator.py`. The knowledge base knows of no single kitchen or task, is saved, and may be shared. The mind is thrown
away after each input.

`knowledge_systems/frames/digital_twin` and `knowledge_systems/frames/coraplex` lie in it too, each for one package of CRAM. The folders above know of neither, only of KRROOD.

**What is in the code and what is not.** Certain things and actions are only named in the frames, in the library and in files: what else they are called, idioms such as taking
out the trash, and what a verb means with certain things are in `knowledge/words.json`. `test/test_nothing_built_in.py` fails if the code that works with the frames names one
of the library. The patterns of English sentences are code (`reading/`), and what they do not cover needs a model that reads.

**Adding something.** An action, event, situation, story, room or state of a room is a description as data and takes no code. A thing or a surface
is a description as well, or a dataclass in `entities.py`. Another way to read texts is a subclass of `InputReader`.

## Actions are actions of KRROOD

Every `Action` is an `AssertiveKnowledgeAction` of `krrood.planning`. What it expects and what it changes are written once, as before, and
`precondition()` and `effects()` give them in KRROOD's query language (`frame_classes/symbolic.py`). So KRROOD can tell what would be so afterwards:

```python
robot, cup, shelf = Robot(location=table), Cup(location=table), Shelf()
lifted = State().apply_action(action=PickingUp(robot=robot, target=cup))
there = lifted.apply_action(action=Navigating(robot=robot, target=shelf))
placed = there.apply_action(action=Placing(robot=robot, target=cup, destination=shelf))  # refused before the robot is at the shelf
literal(cup).location.tolist(state=placed)  # [shelf], while cup.location is still the table
```

This only says what follows from what is known. Nobody is told to do it, and nothing here searches for a plan. KRROOD refuses an action whose
expectations are not known to be met, while an answer of this system says which ones are open.

## Storage

`--store` keeps what was learned: new frames, other words for them, what was seen, and the history. A name that ends in `.db` or `.sqlite` is a SQLite
database, where each save is one transaction that writes only what changed. If somebody else has saved in the meantime, the save is
refused instead of undoing theirs. Anything else is one JSON file.

What was learned can also go into the tables of KRROOD's ORMatic, in the same database as the worlds of the digital twin:

```python
from krrood.ormatic.utils import create_engine
from kr_systems.knowledge_systems.frames.digital_twin.orm.saving import create_tables, load_knowledge, save_knowledge  # after `python scripts/generate_orm.py`, once

engine = create_engine("sqlite:///cram.db")
create_tables(engine)
with Session(engine) as session:
    save_knowledge(knowledge, session)
    session.commit()
```

| | `--store learned.db` | ORMatic |
|---|---|---|
| Needs | nothing more | all of KRROOD, and generated tables |
| In one database with the worlds of the digital twin | no | yes |
| Queries inside the database, also in EQL (`eql_to_sql`) | no | yes |
| Saving 175 things and 67 actions | 0.02 s, only what is new | 1 to 3 s, everything again |
| Somebody else saved in the meantime | refused | not noticed, the last one counts |

As in CRAM, the generated tables are not part of the code. ORMatic leaves out fields that can hold a number, a word or a truth value without saying so, and
cannot save a field called `is_part`. `knowledge_systems/frames/digital_twin/orm/model.py` takes care of both.

Our own database stays the default until this is a part of CRAM. Both are made from the same dataclasses, beginning with `Store`, so there is one format
to look after. A test fills every field of every section and has ORMatic save and load it, so a new field that does not fit is noticed at once. To move:

```
python scripts/copy_knowledge.py learned.db sqlite:///cram.db    # and the other way round to go back
```

## Asking the frames

Queries are written in KRROOD's entity query language (EQL), **like those over a world of CRAM**: variables of classes, their attributes, and predicates between them.
Nothing is worked out until a query is evaluated.

```python
from krrood.entity_query_language.factories import entity, not_, set_of, variable, variable_from
from kr_systems.knowledge_systems.frames import BelongsIn, Causes, Enables, Frames, Involves, KnownAction, KnownFrame, KnownThing, Requires  # or Frames from the folder digital_twin
from kr_systems.knowledge_systems.frames.frame_classes.entities import Plate, Surface, Vessel

frames = Frames()  # an ordinary household, or Frames(knowledge) with what was learned
vessel, plate, place = variable(Vessel, frames.stored), variable(Plate, frames.stored), variable(Surface, frames.stored)
fridge, drawer = variable(frames.kind("Fridge"), frames.stored), variable(frames.kind("Drawer"), frames.stored)
thing, anything = variable(KnownThing, frames.stored), variable(KnownFrame, frames.stored)  # all things, and whatever there is
action, other = variable(KnownAction, frames.stored), variable(KnownAction, frames.stored)
step, state = variable_from(action.steps), frames.states()

entity(vessel).where(vessel.weight != None, vessel.weight < 0.1)  # light vessels of which the weight is known
entity(thing).where(thing.material == "cardboard", BelongsIn(thing=thing, place=fridge))
entity(place).where(BelongsIn(thing=plate, place=place))  # where plates are kept
entity(anything).where(Causes(frame=anything, state="clean", value=False))  # what makes something dirty, done or not
entity(action).where(action.before.robot.hand_empty == False, action.after.robot.hand_empty == True)  # what frees the hand

set_of(action, other).where(Enables(first=action, then=other))  # what makes what possible
set_of(action, state, other).where(  # and by what, of the same drawer
    Causes(frame=action, state=state, of=drawer), Requires(frame=other, state=state, of=drawer)
)
set_of(action, thing, thing.location).where(  # what cleans, and where it is kept
    Causes(frame=action, state="clean"), Involves(whole=action, part=thing, role="tool")
)
```

**Variables.** `frames.stored` is what `world.semantic_annotations` is for a world. What is stored of a vessel passes for an instance of the class `Vessel`, so
`HasType(variable=thing, types_=Vessel)` works as well, and KRROOD knows the types of its slots. Kinds that are only described in a file have no class to import, and
`frames.kind("Fridge")` gives it. `KnownThing`, `KnownAction`, `KnownEvent`, `KnownRoom`, `KnownSituation`, `KnownStory`, `KnownEndState` and `KnownMovement` stand for all
frames of a sort. `frames.states()` stands for everything that some frame requires or causes.

**Attributes** are the slots, such as `vessel.weight`, and for what is done or happens there are the frames `before` and `after` it. What nobody has said is found by `== None`
and left out by `!= None`, like a field of CRAM that is not set.

**Predicates** (`knowledge_systems/frames/asking/verbs.py`) are those of KRROOD, written like `SupportedBy` of the digital twin. There are fourteen for what is between two of them, none belongs to a certain action or thing, and
KRROOD can say them in English (`verbalize_expression`):

| predicate | short form | asks |
|---|---|---|
| `IsA(frame=, kind=)`, also `IsAKindOf` | `x.is_a(y)` | whether it is that, or a special case of it |
| `HasSlot(frame=, slot=)` | `x.has_slot(slot)` | whether it has such a property at all, whatever its value: the slot `"open"` finds what is open or closed |
| `IsFixed(frame=, slot=)` | `x.is_fixed(slot)` | whether what it has there is always so, and not only usual |
| `IsDoubtful(frame=, slot=)` | `x.is_doubtful(slot)` | whether a person should look at what was said there, because it is unlike similar things. `slot.doubt` says why |
| `Involves(whole=, part=)` | `x.involves(y)` | whether it plays a part: a tool or step of an action, a part of a thing, what a room has, a situation shows or a story tells. `role="tool"` asks for one role |
| `BelongsIn(thing=, place=)` | `x.belongs_in(y)` | whether it is usually kept there |
| `CouldGoIn(thing=, place=)` | `x.could_go_in(y)` | the same, or it could be if nothing of that is there |
| `IsUsedIn(thing=, action=)` | `x.is_used_in(y)` | whether people usually do that with it |
| `CouldBeUsedIn(thing=, action=)` | `x.could_be_used_in(y)` | the same, or it is of use for it at least: an egg can be fried in a pan or a pot, and not in a mug. What can be done with everything, such as picking up, does not count |
| `Requires(frame=, state=)` | `x.requires(state)` | whether that has to be so for it |
| `Causes(frame=, state=)` | `x.causes(state)` | whether that becomes so by it, or may become so |
| `Enables(first=, then=)` | `x.enables(y)` | whether it brings about something that the other one requires, of the same thing |
| `CallsFor(frame=, other=)` | `x.calls_for(y)` | whether that is usually done for it: before an action, after an event, or to reach an end state |
| `Precedes(first=, then=)` | `x.precedes(y)` | whether it usually comes first: as a step, in a story, or because it makes the other one possible |

What stands second is a variable, a class, a frame, a name such as `"Fridge"`, or a class or annotation of the semantic digital twin. A state is written like `"clean"` or
`"target.clean"`, with `value=False` for the opposite, or is a variable as well. `event.chance_of("broken", of=vessel)` is a number, to be compared like an attribute.

**Short forms.** Every predicate is a method as well, and there are variables that are made already: `frames.things()`, `actions()`, `events()`, `rooms()`, `situations()`, `stories()`,
`end_states()`, `movements()`, `steps()`, and `all()`. Both forms find the same, and can be mixed:

```python
thing, action, other = frames.things(), frames.actions(), frames.actions()

entity(thing).where(thing.is_a("Vessel"), thing.weight != None, thing.weight < 0.1)
entity(thing).where(thing.belongs_in("Fridge"), thing.material == "cardboard")
set_of(action, other).where(action.enables(other))
```

**With the semantic digital twin**, an annotation can stand in every predicate as it is, next to CRAM's own. Nothing has to be looked up first:

```python
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug, Table
from kr_systems.knowledge_systems.frames.digital_twin import BelongsIn, IsSingleUse, LocationOf, frames_in_use

mug, table = variable(Mug, world.semantic_annotations), variable(Table, world.semantic_annotations)
entity(mug).where(
    SupportedBy(supported=mug.root, supporting=table.root),  # CRAM's own
    not_(BelongsIn(thing=mug, place=table)),  # frames, from here on
    LocationOf(thing=mug) == table,
    not_(IsSingleUse(thing=mug)),
    frames_in_use().frame(mug).material == "ceramic",  # a plain fact, see below
)
```

| | CRAM | Frames |
|---|---|---|
| Yes or no | `IsPartOfARobot(body=grip)` | `IsSingleUse(thing=mug)`, `IsOpen(thing=bottle)`, `LeavesWaste(action=action)` |
| A value | `NamedContainerKind(body=container) == kind` | `LocationOf(thing=mug) == table`, `ToolOf(action=action) == "Sponge"` |
| Between two | `SupportedBy(supported=mug.root, supporting=table.root)` | `BelongsIn(thing=mug, place=table)`, `IsUsedIn(thing=mug, action=action)` and the others in the table above |

* **What the world says counts first.** `LocationOf(thing=mug)` is the table that the mug stands on, and can be compared with an annotation or with a name such as `"Table"`. If somebody noted
  that a mug is of steel, its material is steel, and `WashingCareOf(thing=mug)` follows from that. Size, colour, weight and whether it is open, held or clean are taken from the world too, if it has
  them. The frames read the world by themselves, without the property system. What the world does not say is filled with what is usual of such things. `BelongsIn(thing=mug, place=...)` stays
  about where such things are kept, and `ChanceOf(frame=mug, state="material", value="plastic") > 0.1` says how often something is so in general.
* **There is one for nearly every slot** (`knowledge_systems/frames/asking/predicates.py`): `Is` and the slot for yes or no, the slot and `Of` for a value, and a verb stays as it is (`LeavesWaste`). They are made
  from the frames that people wrote, so a new slot has one at once. A slot that was only learned has no class of its own, and `SlotValueOf(frame=mug, slot="insulated")` asks for it.
* **Plain facts about a thing have none here** (`GENERIC`): material, weight, height, width, length, capacity, colour, finish, form, opening, whether it has a handle and whether it is hard. The property
  system has `MaterialOf`, `WeightOf` and so on for them, so everything can be imported from both and no name is there twice. The frames keep values of their own, since they need them to recognise
  things and to act, and neither system depends on the other. Whoever has only the frames asks for the slot: `frames.frame(mug).material == "steel"`. There too the world counts first.
  `width`, `length` and `weight` mean the same in both: the shorter side without a handle, the longest one with it, and the weight with whatever is in it. Where nobody has looked the numbers may
  still differ, since each has its own: a bottle usually is a filled one here, while the property system cannot tell and gives the weight of an empty one up to that of a full one.
* **What they go by** is `Frames()`, an ordinary household, which is laid out when it is first needed and takes some seconds. For frames of what was learned, say
  `use_frames(frames)` once. Inside of `frames.asking(...)` they go by those frames. A stored frame always goes by the frames that it is from.
* `== False` finds what is known not to be so, `== None` what is not known, and `not_` both, as in CRAM.
* The other form, `frames.frame(mug).location == "Shelf"`, still works for every slot. `example_in_a_world.py` shows the new one.

**Everything in a world, without an instruction.** `frames.of_world(reader)` makes a frame of its own for every thing, place, door, handle, leg and wall that
has an annotation in the digital twin. Each has what was seen of it, what is usual, its parts and what such things are used for:

```python
here = frames.of_world(WorldReader(world=world, context="kitchen"))
thing, action = here.things(), frames.actions()

entity(thing).where(thing.part_of == here.frame_of(fridge))      # its door, its drawer, its panels; fridge is the annotation
entity(thing).where(thing.is_a("Door"), thing.open == False)
entity(action).where(CouldBeUsedIn(thing=here.frame_of(mug), action=action))
here.frame_of(mug).location                                      # the frame of the shelf that it is on
here.frame_of(mug).annotation is mug
```

In the kitchen of CRAM these are 115 frames. `purposes`, `is_used_in` and `could_be_used_in` say what people do with such things, and not what a robot should do. Openings
in walls and doorways get no frame, as there is nothing there, and the room is the frame `Scene` or `Kitchen` that lists everything. Without `room=` and without a robot, a world
with several rooms is taken for one. The core does the same for any world that it is told of: `generator.recognise(beliefs).representation()`, where `Beliefs.components` has the
doors and handles. Uses come from the actions that the knowledge base
has met. `Frames()` has met all of the library, and for a fresh one `learn_library(knowledge)` does that. That nobody can tell what is going on there is a remark and no problem.

`frames.in_world(reader)` gives everything in a room together with the place where it is (`seen.stands_on`, `seen.is_in_place`), read in the same way as for the answers. The
classes of the digital twin are not those of the frames: `IsA(frame=thing, kind=Mug)` takes its `Mug`, but `variable(Mug, frames.stored)` with it finds nothing.

**With one answer**, which is about certain things:

```python
shown = frames.in_answer(answer, reader)
thing, action = shown.things(), shown.actions()  # or variable(Vessel, shown.stored)
entity(thing).where(thing.is_supposed("weight"))  # whose weight nobody has seen
need = variable_from(action.lacks)
set_of(need, need.brought_about_by).where(action.is_wanted)  # what is missing for what was asked for, and what brings it about
first, then = shown.actions(), shown.actions()
set_of(first, then).where(Enables(first=first, then=then))  # by what it does to the very same thing
```

**Whether it is the same thing** depends on what is asked. Stored frames are about kinds, so `PickingUp` enables `Pouring` since what is picked up *can be* what is
poured from: both fit a vessel. `of=thing` says it for one kind or one annotation, and the same variable in two conditions is the same thing. In an
answer the roles are filled, and `enables`, `causes` and `requires` say whether it *is* the same one: picking up the mug enables putting down that mug, and not another.

* `thing.has_slot("open")` finds what is open or closed, and `thing.open == True` what is usually open. A state that a thing cannot be in is `does not apply`:
  `mug.peeled`. In a query that is like what is not known.
* `IsFixed(frame=thing, slot="material")` finds what is always of the same material: a wooden spoon is of wood, or it would be something else. A `Glass` is not
  among them, since some are of plastic. The few such facts are listed in `frame_classes/fixed.py`, and only a person adds to them. They are inherited, and neither a
  description, an observation nor an answer changes them. If something is clearly seen to be otherwise, it is another kind of thing: a "paper cup" of ceramic with
  the size of a mug is held against the other frames, taken for the one that fits, and nothing is learned from it. That a thing `IsA` vessel is always so as well,
  and `change.is_certain` says the same of what an action brings about.
* `thing.washing_care` says how careful one usually is when washing it: `little`, `some` or `much`, in that order, so `thing.washing_care > "some"` works
  for what it is known of.
  It follows from what the thing is usually made of, and is as sure as the material is (glass 0.93, much care for glass 0.85, so 0.79 for a `Glass`). A new kind of
  glass needs no entry. What is said of a kind itself counts more: a `CuttingKnife` is steel, but sharp. If the material of one thing was seen or said, that counts for it.
* `thing.single_use == True` finds what is usually thrown away after use, such as a paper cup or an empty can. `has_slot("washed")` does not hold for these, although it does for other vessels.
* A frame says what a thing is usually made of, and not what follows from that: whether it breaks, burns, stands heat, soaks up water, is sharp, is sticky or stains, and how
  dense or brittle a material is. `thing.fragile` is an error that says so, no model is asked for it, and what one says of it all the same is left out. The property
  system answers such questions. Neither of the two needs the other. What usually happens in an event stays here, such as how often a glass that falls breaks.
* The checks of what a model says still have to know that steel is heavy and that glass breaks. They have a list of their own for that
  (`knowledge/physics.py`), which no query finds and no model is told. A material that a model describes itself is not in it, so weights are not checked against that one.
* Care and single use are advice. They are shown when something is washed, and change neither the steps nor what is refused.
* A word that is in no list is an error: `thing.colour == "redd"`.
* What nobody has said is `not known`. In a query it is what `None` is in CRAM. `thing.single_use == False` finds what is known to be kept.
  `not_(thing.single_use)` and `thing.single_use != True` also find everything of which it is not known. To ask whether it is more or less, or to sort by it, is an
  error, so ask for what is known first: `where(thing.weight != None, thing.weight < 0.1)`.
* A state by itself says nothing of the role: `held == True` is the same for the source of pouring and the target of picking up. So a query that joins `causes` and `requires`
  needs `of=thing` in both, or `enables`. A state that is about two things, such as `robot.location == target.location`, is only equal to one with the same roles.
  `enables` compares what these roles stand for.
* In the short form, what comes before the dot has to be a variable if `y` is one. With a predicate a variable can stand on either side alone.
* A variable stands for general frames as well, so what belongs in a `Sink` also belongs in a `Surface`. A slot gives the most usual one: `thing.location`.
* EQL goes through all pairs from left to right, so the condition that leaves the least should come first.
* A slot or frame that does not exist is an error that says which name comes close. EQL itself would pass over it and find nothing.
* `Frames` is a copy of what is known at that moment, and reads only. No language model is asked, unless you allow it as below.

### When something is missing

As in Minsky's paper, procedures are attached to the frames (`frame_classes/attached.py`). A more special frame inherits them, or has its own instead, and
`frames.frame("Cup").attached` shows them:

| Trigger | When | What is done |
|---|---|---|
| if needed | a query needs a slot without a default | the usual value is found, also for a slot that only other frames had so far, or none |
| if unknown | there is no frame for a thing or an action | a frame is made |
| if added | a model described a new thing | it is linked to where it is kept and to the actions that use it |
| if it does not fit | what is seen contradicts the frame, is far from usual, or has no slot | another frame is tried, or the frame gets the slot that it lacked |

In a query they only run if you switch them on:

```text
with frames.asking(model) as asked:          # a LanguageModel, or nothing for the library alone; at most 10 things are looked for
    frames.frame("Samovar").weight           # Mass(4, low=2, high=7), though there was no frame for a samovar
print(asked)                                 # what was looked for, and who had the answer
```

* What is known already comes first, then the library, and the model last. A mere guess for all things, such as that they weigh 0.3 kg, does not count as known.
* A new thing is asked for in short questions, one topic after another, as during an instruction. To ask for all at once, pass `ModelDescriber(model=model)`.
* Whatever does not need a model is decided by rules, so that the same request gives the same structure: roles have the names that known actions have, the main change is called after the verb (`target.peeled`), the conditions and their order follow from what is in the hand and where it is done, parts have the names that known things have, and facts of an action are those that some known action has.
* Every prompt is built by `Contract.prompt`: one sentence on who the model is, one on the task, the same conventions, and sections with registered names in one order (`SECTIONS`). `test/test_prompts.py` checks this for all of them, and that no rule names a particular thing or action.
* A new action is asked for in short questions as well (`writing/action_questions.py`): who takes part, what is different afterwards, what has to be true first, how
  it is done, what usually plays the roles, and what people know besides. Each answer is checked before the next question, and each question offers only what the
  frames of those who take part allow, with two known actions as examples in the form of the answer. Which action repairs a condition is not asked if it follows from
  the frames before and after of the known actions (`knowledge/mending.py`). If an answer contradicts itself, the model is told exactly what goes against what.
* The question is made from the slot (`writing/slot_questions.py`): its type, unit and allowed words say what an answer has to look like.
* An answer goes through the same checks as everything a model says. It is marked as its word, a new frame is provisional, and what a person said or what was seen
  always counts more. Fixed facts cannot be changed by it.
* What is so only at the moment, such as whether a cup is clean, is never asked for, and nothing is guessed about a `Person`.
* The query has to be evaluated inside the `with`. EQL evaluates late, so call `tolist()` there.

A property that no frame has yet (`frames.frame("Cup").insulated`) takes two questions. The first asks what it is: whether it holds a truth value, a number with
a unit or a word, and which is the most general frame that has it, so that all below inherit it. The second asks what is usual for a cup, as for every slot.

* The answer can also be that it is nothing, or another word for a slot (`heaviness`). Then the error says so.
* A name that is close to a known one (`wieght`) counts as a slip in the spelling. Nobody is asked, and it stays an error.
* What is said of the new slot is kept, saved and provisional like everything else that a model says.

While an instruction is worked on, the last two triggers run by themselves:

* If a thing is seen with a property that no frame has, it gets a slot as above. If nobody can say what it is, a remark says that it is ignored.
* If a named thing is far from usual (`far_off` in `knowledge/settings.py`), such as a cup of 9 kg, a model may say that the frame lacks a slot of any type, or that
  it may be something else. It keeps the name that it was given, a remark says what is odd, and one such observation does not change what is usual.
* A thing that a model describes on the way is linked to the actions that use it. What was not linked before is linked by `--fill`, when there is time.

`frames.frame("Pouring")` is a single frame, with all that is stored as plain attributes (`needs`, `steps`, `changes`, `roles`), as described in
`knowledge_systems/frames/asking/known.py`. `example_asking.py` asks these questions and more, and prints the answers.

### Slot by slot

Answers and stored frames can be queried like everything else in CRAM (`knowledge_systems/frames/digital_twin/querying.py`), and in one query with the digital twin:

```python
frame = variable(FrameNode, answer.frames)  # an answer, as it is
slot = variable_from(frame.slots)
set_of(frame, slot).where(slot.status == "default", slot.confidence < 0.6)  # what is only supposed

known = variable(KnownSlot, known_slots(knowledge))  # what is stored
entity(known.frame.name).where(known.name == "tool", known.typical == "Sponge")  # what a sponge is used for

match = variable(Match, typical_of(reader, knowledge))  # what stands in this room, each with its frame
usual = variable_from(match.frame.slots)
entity(match.annotation).where(usual.name == "material", usual.typical == "ceramic")  # what of that is usually ceramic
```

`matches(answer, reader)` pairs the frames of one answer with what they are about. Stored frames are classes, which EQL does not look into, so
`known_frames` and `known_slots` lay them out as the same objects as above, as they are at that moment. `slot.typical` is a name, and `slot.link` the frame of that name. `learn_library(knowledge)` takes in the whole library first.
With ORMatic (see above) a database answers such queries itself, but only from the records of what was learned: that a juice carton
has a screw cap is inherited, and not found there. In these, lists are followed with `.target`. `variable_from` must not be used,
since `eql_to_sql` then pairs everything with everything. `example_queries.py` asks five questions both ways.

## Action designators of Coraplex

Coraplex describes an action by a class with fields, and an underspecified designator leaves some of them open. `knowledge_systems/frames/coraplex` takes
such a designator and says what the frames know about it:

```python
from kr_systems.knowledge_systems.frames.coraplex import DesignatorAdvisor

advisor = DesignatorAdvisor(generator=generator, reader=WorldReader(world=world, context="kitchen"))
(advice,) = advisor.advise(a(PouringAction)(target_container=bowl.root, arm=arm), substance="Milk")
advice.field("source_container").suggested  # the milk carton, as an annotation of the digital twin
advice.added["amount"]  # 200 ml, usually 50 to 400: Coraplex has no field for that
print(advice)
```

The frames say what is usual, and whoever carries out the action chooses. If several are equally usual, such as two countertops, they are all named,
none is `chosen`, and `by_rank` has them in one group. Where they lie or how far away they are plays no part in it. If one of them has a cooktop or an
oven built in, that is said with it (`choice.candidates`) and does not make it less usual.

```python
place = advice.field("goal_pose")
place.entity  # None: a countertop and the island are equally usual
place.by_rank  # ((countertop, island),), and after them what is less usual
```

What something is poured into is told by what both are for: milk is there to be drunk, so of what stands around a mug or a glass is usual, a vase or a bowl only possible, and
what is for cleaning unlikely. If nobody says what is poured, what is usually in the source tells it. Whether a mug is full already is not looked at here.

Every field of Coraplex stays as it is, with its own default. The frame adds what usually fills an open field, what else is known of the
action, and what it expects. Nothing is written back into the designator and nothing is carried out. Poses, grasps and arms are left to Coraplex.

The printout has the frame before the action and the one after it. If an action of Coraplex has several steps, such as `PickAndPlaceAction`, each step
is given as the one before should leave the world.

The frame after an action is the ideal case, and it is there before anything has been carried out. If one likes, it can be held against the digital
twin once the step has ended, to compare what should have happened with what did. The frames do not need that:

```python
outcome = advisor.check(advice)
outcome.is_as_expected  # False if Coraplex let go of the milk above the table
print(outcome)  # target.location (milk) should be table, but is on nothing, somewhere above table
```

That only reads the world and says what it finds. It changes nothing, stops nothing and proposes nothing, since what follows from it is up to Coraplex.
What the digital twin does not say is `not visible` and does not count as a difference.

If the frames left open which thing it is, such as which of two mugs is poured into, whoever chose has to say so. Otherwise that part is `not checked`,
and the outcome says so. If something ended up in a place that is usual but not the most usual one there was, that is as expected as well, and
`outcome.is_first_choice` is False:

```python
outcome = advisor.check(advice, target=mug)
print(outcome)  # target.empty (mug) should be false, but is true: nothing was poured into it
```

Each of `outcome.findings` is a `Statement` of the common core and a hypothesis, so it can be asked about in one query with those of the other systems:
`entity(said).where(StandingOf(statement=said) == "disagreed")`. What is usual of a kind of thing stays `open` by this: that the robot put the milk into
the fridge because the frames said so is no evidence that milk is usually kept there.

It covers `NavigateAction`, `PickUpAction`, `PlaceAction`, `PouringAction`, `MoveAndPickUpAction`, `MoveAndPlaceAction` and
`PickAndPlaceAction`. Which field belongs to which role is written down as names in `knowledge_systems/frames/coraplex/correspondence.py`, and Coraplex is never
imported. If something is renamed there, `check_against(classes)` says what, and only that file has to change.

* Sets of things to be put away and of substances to be poured. Claude wrote down what counts as right before the first run on each. In the first three
  the kitchen has seven surfaces. The fourth has three kitchens that each lack some of the usual places, and no container made for what is poured.

  | set | right place: written by hand only | with what a model added | with second-best places | right source: by hand | with a model | with second-best |
  |---|---|---|---|---|---|---|
  | first | 15 of 24 | 22 | 24 | 6 of 8 | 8 | 8 |
  | second | 8 of 17 | 15 | 17 | 2 of 10 | 8 | 9 |
  | third | 10 of 14 | 11 | 13 | 3 of 8 | 6 | 7 |
  | fourth | not run | 4 of 29 | 27 | not run | 2 of 11 | 8 |

  Each change was made after seeing the sets before it. On the fourth set, the first run after the change gave 27 of 29 places and 6 of 11 sources. The
  other two sources came from mending two mistakes that this run showed.
* Of several usual places the most usual comes first, and among the special cases of one the plainest: a cupboard before a fridge, which the digital
  twin says is a cabinet too.
* If nothing usual is there, the next best is suggested with the fit `instead`, and never as settled. For places and vessels a model said what that is, one by one.
  Otherwise it is whatever is of the same family, such as any jar for a jam jar, which for vessels comes first. What usually holds something else is never suggested: vinegar does not
  come from the soap bottle.
* What is poured, measured again with second-best vessels (`other_vessels`). Two new kitchens had their expected answers written down first, and they
  count as they came out at the first run: 15 of 19 and 17 of 17 sources, up from 11 and 13.

  | set | before | after |
  |---|---|---|
  | first, second, third, fourth | 8 of 8, 9 of 10, 7 of 8, 8 of 11 | 6, 10, 8, 11 |
  | CRAM's kitchen, and with other things | 10 of 11, 3 of 7 | 11, 6 |

  In the first set juice and oil had no right source, and now a jug is suggested for both. A model said so with a confidence of 0.6 and 0.2.
* A vessel that is for cleaning is no second-best one, unless what is poured is for cleaning as well.
* Still open: a book without a shelf gets no suggestion, and neither does soup if there is only a pan. Broth comes from a jar before a pan. A jug as a
  source for oil or vinegar is only a guess of the model.
* Whole kitchens. What counts as right was written down before the first run, by single pieces of furniture, and only the first suggestion counts.

  | kitchen | right place, before | after | right source, before | after |
  |---|---|---|---|---|
  | CRAM's `KitchenEnvironment`, 28 things added | 15 of 28 | 28 | 9 of 11 | 10 |
  | the same with 25 other things | 14 of 25 | 25 | 2 of 7 | 3 |
  | one full of drawers and shelves in the wrong furniture | 8 of 21 | 21 | | |
  | another such one, written after the last change | 12 of 25 | 25 | | |

  The first three helped to make the rules, so only the last says how they do on something new.
* The beliefs say of a shelf or a drawer which furniture it is a part of (`Beliefs.inside`), as the digital twin has it. A drawer of the fridge is a
  place for eggs and not for forks, a shelf in the cupboard comes before one below a table, and a cupboard with an oven in it is named last
  (`mind/storage.py`).
* `source_container` takes a `Tool`, and of all containers in the digital twin only `PouringCup` is one. The advice says so when it names a milk carton.
* Something that is on no surface is refused, since the frames could not tell where it is.

## Limits

* `width` is the shorter extent across without a handle, `length` the longest with one. How wide a hand opens, and where it takes a thing, is known to
  the robot and not to the frames.
* An expectation is held against the world as it is believed to be now. Two actions that need the same hand are not weighed against each other.
* Without a model, texts are read by patterns: "verb object preposition object", "X is ...", a verb in the past, and common ways to put these. Of 85, 50 and
  42 requests that it had not been built for, 62, 38 and 38 gave frames at the first try, and a few of those were misread. What they showed was then mended, so
  the later count (83, 46 and 41) says less.
* On 150 requests that other people wrote, drawn at random and not looked at before the code was finished, it got 102 right, 12 partly right and 5 wrong, and
  gave no answer to 31. The version before got 67, 17, 16 and 50 on the same ones. 100 were short (VirtualHome and BEHAVIOR-1K: 61 right, 5 wrong), and 50 were
  sentences about household tasks (ALFRED: 41 right, none wrong). Claude wrote the expected answers beforehand and gave the scores, so nobody else has checked
  them. What the test showed was then mended, so a new count on the same requests would say less.
* Long descriptions in several sentences are still the hardest. Of the 100 from the earlier rounds 30 get no answer, and the others were not scored again.
* Some words are still misread: "putting on tags" is taken for wearing them, "vacuuming vehicles" for vacuuming the floor, "under the sink" for on it, and
  packing a beach bag for putting the bag into a box.
* Buying, selling, sleeping, relaxing, "hide the presents" and "feed the cat" need a model, since nothing in the library stands for them.
* Without a model, the checks still miss some false facts. Of 128 that were written after the checks were done, they caught 96, marked 17 as doubtful and missed 15
  (`python test/planted.py --facts test/planted_facts_second.json`). The version before missed 65 of the same ones. Of 71 true ones, 2 were not used and 3 marked. Claude wrote both the facts and
  the checks, so a real model may well make other mistakes. What gets through stays until somebody observes or corrects it.
* The list of doubtful facts also has many that are right, since most of the library was only estimated and small families have little to compare with.
* What may have happened in an event is always a yes-or-no matter. How much was spilled cannot be said.
* Little has been asked through the API yet: one new thing and five attributes (see `STATUS.md`). The contracts are tested with stand-ins, and those of the attached
  procedures with nothing else. Haiku and Sonnet answered questions about five frames as helpers in the Claude app, for the
  version before this one.
* Files saved by the version before this one can be read. What they say of breaking, burning and the like is left out, except of things that a person has added. The steps in them are sentences, and stay sentences without an action.
* Files that are older and also kept forces and speeds are refused.
