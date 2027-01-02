# The causal system

It says what makes an everyday action turn out as it does: which **variables** matter, which act on which and by what **mechanism**. From that it works out what would happen if something were
done differently, why something went wrong this time, and what to change. It keeps what really happened, and has its model revised by that. The [coordinator](coordinator.md) asks it before a step and after a try that failed, so far only in simulation. No real robot has used it.

It is built, asked and queried like the other systems, from [the common core](shared.md), which has to be installed too. It needs none of the others, and changes nothing
in CRAM. It only gives advice: whoever carries out an action decides.

Some milk was spilled, and it is known that the carton was tilted fast and held high (`python demos/causes/pour_and_spill.py`):

| question | answer |
|---|---|
| What if it is only tilted fast? | nothing is spilled, but too much is poured |
| If nobody had seen how it was poured, what could explain the spilling? | poured over the edge of the mug; or fast and from high up; or from high up and lumpy; or from high up into a narrow mug |
| Why was it spilled this time? | because it was tilted fast, and because it was held high. Each made the difference |
| What to do otherwise? | tilt at medium speed or slowly. To hold it lower would have prevented the spilling, but still poured too much |

Which variables matter and what acts on what comes from a language model, for any action. The answers are worked out from that. No cause is written in the code.

## Asking

`CausalSystem` of `knowledge_systems.causal` knows no world. The one of `knowledge_systems.causal.digital_twin` is the same, and it looks at the digital twin first, see [below](#numbers-and-the-digital-twin).

```python
from krrood.entity_query_language.factories import a, cause, entity, set_of, variable
from kr_systems.knowledge_systems.causal import *
from kr_systems.knowledge_systems.causal.digital_twin import CausalSystem

system = CausalSystem()
pouring = system.model_of("PouringAction", object=carton.root, goal=mug.root)

pouring.what_if(tilt_speed="fast")                                     # what would happen?
[time] = pouring.explain(tilt_speed="fast", pour_height="high", spilled_amount="some")
time.causes_of("spilled_amount")                                       # why did it happen?
time.had(tilt_speed="medium")                                          # and if only that had been otherwise?
time.remedies                                                          # what to do so that everything goes well?
```

Before acting, and when nobody knows the names of variables:

```python
[soon] = pouring.explain(tilt_speed="medium")
soon.open_questions                         # such as "Is contents form really smooth? If it is lumpy, poured amount is too much"
soon.safe_changes                           # what goes well whatever nobody has seen.  Empty here, so better find out

with system.asking(Claude(client=anthropic.Anthropic(), model="claude-sonnet-5-6")):
    [time] = system.what_happened("Pouring", "The milk carton was wet from the fridge and slipped in the hand, and milk went all over the table.")
```

The model had no word for a wet carton. Sonnet 5.6 added `object wet` and `object slips`, and the remedy that follows is a firmer grip.

**Several actions.** A failure can have its cause in an earlier action. `python demos/causes/slipped_later.py` pours milk into a mug for too long and then drops it while carrying:

```python
both = system.sequence(("Pouring", {"object": carton, "goal": mug}), ("Carrying", {"object": mug}))
[time] = both.explain(pouring_stop_timing="late", pouring_goal_room="just enough", carrying_grip_force="light", carrying_object_dropped="yes")
time.remedies                               # to stop pouring on time, since milk that runs over makes the mug slippery
```

**Actions that CRAM joins from others** are known as well: `MoveAndPickUpAction` is navigating and picking up, `MoveAndPlaceAction` carrying and placing, and `PickAndPlaceAction` picking up and placing.
`links.json` says what one step leaves for the next, so that no model has to be asked.

The same in EQL:

```python
one, other = variable(CausalVariable, pouring.variables), variable(CausalVariable, pouring.outcomes)
set_of(one, other).where(Causes(cause=one, effect=other), CanBeChosen(variable=one))     # what can be done about which outcome?

fact, effect = variable(Fact, time.facts), variable(Fact, time.facts)
set_of(fact, effect).where(IsWanted(fact=effect) == False, IsCauseOf(cause=fact, effect=effect), IsUnusual(fact=fact))

change = variable(Change, time.changes)
entity(change).where(Prevents(change=change, effect=time.fact("spilled_amount")), IsEnough(change=change))
```

| of | predicates |
|---|---|
| two variables, for the action in general | `Causes(cause, effect)`, `DirectlyCauses(cause, effect)` |
| two facts, for one particular time | `IsCauseOf(cause, effect)` |
| a change and a fact | `Prevents(change, effect)` |
| a change | `IsEnough`, `IsSafe` |
| a variable | `CanBeChosen`, `IsCalled(variable, name)` |
| a fact | `IsUnusual`, `IsWanted`, `IsObserved`, `IsWorthFindingOut` |
| anything | `IsHypothesis`, `StandingOf`, `SaidBy`, the same in all systems |

Two things to mind. Names and values have spaces, so `variable.name == "tilt_speed"` finds nothing, and `IsCalled(variable=one, name="tilt_speed")` finds it. And `IsWanted` is `None` for what
is no outcome, so `IsWanted(fact=effect) == False` finds what went wrong, while `not_(IsWanted(fact=effect))` also finds everything that nobody cares about.

**CRAM's own causal queries** run on it too, with `cause` and `causes_effect` of KRROOD, worked out by KRROOD:

```python
from kr_systems.knowledge_systems.causal.circuits import backend_for, class_for

lifting = system.model_of("PickUpAction")
tried = a(class_for(lifting))(grip_force=cause, object_weight=cause)
tried.causes_effect(tried.lift_result == "comes away")
backend_for(lifting, outcomes=["lift_result"]).rank_causes(expression=tried)     # object_weight 0.14, grip_force 0.12
```

`outcomes` leaves out what does not act on what the query is about. These numbers are shares of all cases, with every value counted the same. **They are not how often it happens in a household**, since nobody has said how often anything is so.
`backend_for(lifting, lifting.how_often)` counts what the runs so far had.
`backend_for(lifting, {"object_weight": {"light": 8, "medium": 2}})` takes that into account. `cause` can only stand at what is chosen or given, not at what follows.

Seven actions can be asked for by name, as the other systems or CRAM call them: `PickingUp`, `Placing`, `Pouring`, `Carrying`, `Opening`, `Closing` and `Navigating`, and the four joined ones. For something that nobody has
described yet, a model is asked inside of `with system.asking(Claude(client=anthropic.Anthropic())):`, as in the other systems.
`system.ask_again("Pouring", consider=("tilt angle", "distance to the rim"))` has it answer in terms of what a robot can set or see. It has to say of each whether it matters.

## Numbers and the digital twin

`scales.json` says from which number on a word applies, such as that an object is heavy from 1.5 kg on. So a model can be told numbers. The digital twin counts first, then what the
property system says. What the robot has decided is told too, and what is usual only counts if nobody said anything:

```python
placing = system.model_of("PlaceAction", object=carton, goal=table)     # mass, friction, slenderness, tilt, width and filling are measured
placing.tell(quantity=Quantity.LOWERING_SPEED, number=0.3, source=SourceOfNumber.PLAN)
print(*placing.readings.values())                                       # "lowering speed is fast: 0.3 m/s says ..."
```

A thing of the digital twin that cannot play its part, such as a table as the hand, is refused. Names in the place of things are accepted, and nothing is measured then.

## What the coordinator does with it

* Before a step, it reads the mechanisms as statements that the decisions have to mind.
* After a try that failed, it asks which of the decided numbers was a cause and which way to go (`explain_failure`), and decides that number anew. What somebody saw with their own eyes counts more.
* Each try is kept as a run, a good one too, with what was decided, what was measured and whether it was simulated.

It can change the speeds of lowering, carrying and turning, and the distances to keep. The press of the fingers is blamed but not decided anew, and ways such as "let go only on contact" have no variable yet.

## What it represents

| | is |
|---|---|
| `CausalVariable` | what can be one way or another, with two to four words as values and the usual one. It is `chosen` by whoever acts, `given`, or `follows` from others. An outcome also has values that are wanted |
| `Mechanism` | how one variable follows from its direct causes: rules, and in words what goes on physically |
| `CausalModel` | the variables and mechanisms of one action or event |
| `Situation` | one particular time, with a `Fact` for each variable that says whether it was observed, set, assumed or worked out |
| `ActualCause` | what caused a fact this time, what would have been otherwise, and by which mechanisms |
| `Change` | something that whoever acts could do otherwise, and what comes of it |
| `OpenQuestion` | something that is only assumed, and with which it would go wrong if it were otherwise |
| `Run` | what somebody observed one time |
| `Strategy` | what was chosen under which circumstances, and how often it worked. It comes from the runs alone |

## How it learns

1. A model says how things may act on each other. That is a hypothesis.
2. `compare(pouring, source="simulation", is_simulation=True, tilt_speed="fast", flow_rate="medium", contents_form="smooth")` keeps a run, in a file if the system has one. It speaks for or against each mechanism by
   itself, if the causes that nobody saw make no difference. The `standing` of the mechanism follows from all runs.
3. `system.revise("Pouring")` shows the model what was observed and has it change what it said. The new answer has to pass the same checks, explain every run that the old one could, and explain more.
   It is a hypothesis again. `system.earlier("Pouring")` has the old ones.
4. `pouring.strategies` counts what worked. A remedy that failed more often than not in the runs is offered last, whatever the model says.

To count is all that is done with runs so far. To find patterns over many circumstances needs many runs, and CRAM's own learning would be the place for that.

## What is laid down, and what a model says

| | from |
|---|---|
| What a causal model is, and what it means to set a variable, see it, and ask what would have been | Pearl 2009 |
| When something is a direct cause: to change it alone changes the effect | Woodward 2003 |
| What counts as a cause of something that really happened | the modified definition of Halpern 2015 |
| That causes are named first if they are unusual | Halpern and Hitchcock 2015 |
| How to choose variables: each can be set by itself, none says the same as another, and different ways to the same end are kept apart | Halpern and Hitchcock 2010 |
| To choose another action by what the cause was, the closest that helps | Maldonado et al. 2025, for robot pouring in Bremen; similar in Diehl and Ramirez-Amaro 2022 |
| That a cause can lie in an earlier action, and that failures are foreseen and prevented | Diehl and Ramirez-Amaro 2023 |
| Which variables matter for an action, their values, what is usual and wanted, and every mechanism | **a language model**, so it is a hypothesis for good |
| What an earlier action has to do with a later one, and what somebody's words mean | a language model |
| What would happen, what the causes were, what helps, what is worth finding out | worked out, and nobody is asked. It rests on the model's word, so `said_by` names it |

**Is anything hardcoded?** The definitions above are, and so are the form of an answer, its checks, and a few limits, such as at most five direct causes. For eight actions the code has the name, the roles
and one sentence that says what is meant, so that they are the same as in the other systems, and which variable shows that a thing was lost or something was touched. It has no variable, value, cause or remedy of any action. `CausalSystem(library=None)` begins with nothing. `library.json` holds 13 answers. Eight are of Claude Sonnet 5.6 of 27 December 2026, unchanged: `Transporting`, `Opening`, `Closing`, stacking bowls, cutting bread, warming milk, wiping a
table, and a mug that is bumped. `PickingUp`, `Placing`, `Pouring` and `Carrying` are also Sonnet's. Claude Opus 5.6 extended them by what went wrong in our simulated runs, and described `Navigating`. It also wrote
`links.json` and `scales.json`. **The limits in `scales.json` are its estimates**, and nobody has measured them. All of it passes the same checks and is a hypothesis like the rest.

**What is checked.** Nothing acts on itself. Every cause in a rule makes a difference in some case, every rule decides in some case, and every value can come about. With everything as usual, the rules
give what is said to be usual, and that is a success. Every outcome can go wrong, everything else acts on an outcome, and something can be chosen. If something is wrong the model is told and
asked again, at most three times in all, and then refused. None of this says that a mechanism is true.

**If a file was spoiled,** only the entry that cannot be right is left out, and what the system came with counts in its place. `system.unusable` and `system.unusable_runs` say which, and they stay in the file so that somebody can put them right.

## The papers

* Pearl 2009, *Causality*: structural equations, interventions, counterfactuals. Not read for this; taken from what the papers below and CRAM's documentation say of it, and from general knowledge.
* Woodward 2003, *Making Things Happen*: direct causes. Not read for this either.
* [Halpern 2015](https://arxiv.org/abs/1505.00162), *A Modification of the Halpern-Pearl Definition of Causality*. Read up to its third example. `test_causal/test_textbook.py` has examples 3.1 to 3.3 with the paper's answers.
* [Halpern and Hitchcock 2015](https://arxiv.org/abs/1309.1226), *Graded Causation and Defaults*. Read in part. Only the idea is used and not their ranking.
* [Maldonado, Krumme, Zetzsche, Didelez and Schill 2025](https://arxiv.org/abs/2502.09395), *Robot Pouring: Identifying Causes of Spillage and Selecting Alternative Action Parameters Using Probabilistic Actual
  Causation*. Read except for the appendix and parts of the results. They learn probabilities from simulated trials and use the definition of Fenton-Glynn for probabilities. Here there are no probabilities.
* [Diehl and Ramirez-Amaro 2022](https://arxiv.org/abs/2204.04483), *Why did I fail?* Read in part.

* [Diehl and Ramirez-Amaro 2023](https://arxiv.org/abs/2209.05255), *A Causal-based Approach to Explain, Predict and Prevent Failures in Robotic Tasks*. The introduction, related work and method were read.
* [Halpern and Hitchcock 2010](https://arxiv.org/abs/1106.2652), *Actual Causation and the Art of Modeling*. Read up to the choice of variables.
* [Pomarlan, Hedblom and Porzel 2021](https://ceur-ws.org/Vol-3105/paper28.pdf), *Curiosity-Driven Exploration of Pouring Affordances*. Used as an outside check only.
* [Yamin et al. 2025](https://arxiv.org/abs/2410.23884), *Failure Modes of LLMs for Causal Reasoning on Narratives*. The abstract and introduction were read. Language models take the order of a story for its causes. That is why a model is only
  asked for mechanisms and for what words mean, and the causes of one time are worked out.
* Beckers 2022, on explanations that guide action, as Maldonado et al. tell it: a sufficient reason guarantees the outcome. `IsSafe` is that.

Ours are: asking a language model, words in the place of numbers, the checks, the search for the fewest unusual things that explain something, that all outcomes have to be right for a change to be enough,
how a model is revised, what is worth finding out, and to tie the models of several actions together by what a model says.

## What CRAM has already

| in CRAM | what it does | here |
|---|---|---|
| `cause`, `confounder`, `causes_effect` in KRROOD | works out from a learned distribution which value of a field explains an outcome best | says what acts on what before there is any data. `knowledge_systems/causal` hands that over |
| causal structure learning in KRROOD | finds a graph in data | |
| `causal_relations` of `GraspingAction` and the gripper actions | written by hand: mass, friction, closing speed and others act on whether the object is held. It does not say how | said by a model for any action, with how |
| `failure_diagnosis` in Coraplex | finds which step of a plan that ran led to a failure, by trying it again | says which circumstance or way of acting did, and why |

## How well a model does it

The scripts and questions of these trials are not in this repository. They were made with the first library, before it was extended.

**Against what others found by experiment.** `published.json` had four published results: stacking cubes and dropping balls (Diehl and Ramirez-Amaro 2022), and pouring (Maldonado et al. 2025, Pomarlan et al. 2021).
The model gets their variables, with those that turned out not to matter, such as the colour of a cube, and has to say which matter, in which direction, and what acts directly on what. Each was asked three times:

| | as published |
|---|---|
| Sonnet 5.6 | 75 of 78 |
| Haiku 5.5 | 60 of 75, and 3 that the program could not judge |

All three misses of Sonnet are that a light liquid does not stay in the bowl. That was found with small balls in the place of a liquid. The models may have read these papers, so this shows that they agree with
experiments, and not that they would foresee new ones.

**On 12 household actions** with 21 causes that a good answer should have (`expected.json`, written by Claude, so no independent test), asked twice: Haiku 31 of 42, Sonnet 35 of 42. All 48 answers could be used, 47 at the first attempt.
Typical misses are what holds a book upright on a shelf, and the cover on a bowl in the microwave.

**Learning from runs.** There was no physical simulation then, so a copy of the library in which one mechanism works otherwise took its place. After 40 random runs, Sonnet revised its model.
The outcomes of 500 other runs were predicted in 88 to 99% before and in 100% after, in all five cases. Real runs are noisier than this, and nobody sees everything in them.

**What did not help.** Telling a model which names other models use made two answers about the same action only a little more alike (39 instead of 33% of the names), and made Haiku describe every action like placing or pouring
(27 of 42 causes). So that was taken out again.

## Limits

* Everything is worked out in words. A number only counts by the word that it falls under, so 1.4 kg and 1.6 kg are as different as 0.5 kg and 3 kg.
* How slippery something is under the fingers depends on both surfaces. Only the friction of the object is read.
* There are no probabilities. A mechanism always gives the same, and what hardly ever happens is left out or taken for certain.
* Two answers can use different variables for the same action. Whoever builds on it should ask what there is, or say with `consider` what it can set and see.
* For an event that nobody brings about on purpose, "chosen" is odd: for the bumped mug, the advice is to bump it more gently.
* A sequence can only tie together what its steps have variables for. Pouring does not say how full the mug is afterwards, so that it then has to be carried more slowly is only known once the physics has been asked about that mug.
* If a mechanism sometimes gives one thing and sometimes another, a revision looks for something that nobody has seen. It cannot say "by chance".
* Nothing goes back and forth: a variable cannot act on itself later. Time is only in the order of causes.
* A cause is looked for among at most three facts together, and so are remedies.
* More than 3,000 different cases are refused for CRAM's own queries. Picking up has 6,912, so it has to be said with `outcomes` what is asked about.

## Run it

```bash
source /opt/cram-env.sh && export CRAM_ORM_BUILD=never
pytest test/kr_systems_test/test_knowledge_systems/test_causal        # some seconds
python kr_systems/demos/causes/pour_and_spill.py                      # needs neither a robot nor a key. The same holds for slipped_later.py
```
