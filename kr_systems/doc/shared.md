# The common core of the knowledge systems

What the frames, the properties and the Flanagan system have in common, and nothing that any of them knows. Each system keeps its own role and its own
knowledge, and needs none of the others. The core makes sure that they are all built, asked and queried in the same way. It only needs KRROOD's entity
query language (EQL), and changes nothing in CRAM.

```
                           root of kr_systems
     KnowledgeSystem   Contract   Statement   YesOrNo, ValueOf   Learned   Model
            |              |           |              |
   +--------+--------+-----+-----------+---------+----+-----------------+
   |                 |                           |                      |
 Frames          Properties             SensorimotorSystem       image schemas, causes
 minsky-frames-kb  property-system      sensorimotor-system      (later)
```

## What it gives

| Class | What it is for | What a system adds |
|---|---|---|
| `KnowledgeSystem` | `stored` as the domain of a variable, `asking(model)` as the only place where a model is asked, `hypotheses` | its objects |
| `Contract` | one sort of question: what goes in, the form of the answer, what cannot be right | the wording and the checks |
| `Statement` | where something is from, and what observations say to it | what is stated |
| `YesOrNo`, `ValueOf` | predicates with the form and the behaviour of CRAM's own | what is looked up |
| `Learned` | answers in a file, so that nobody is asked twice | the sorts of answers |
| `Model` | who is asked: `Claude`, `Prepared`, `Recorded`, `Journal` | nothing |
| `NOT_KNOWN`, `DOES_NOT_APPLY` | what nobody has said, the same object in all systems, which a query treats as CRAM treats `None` | nothing |

## Strict in form, open in content

A contract lays down how a model is asked and what an answer looks like. It does not lay down what the answer says.

1. The prompt always has the same build: the task and the rules, then what the model has to know in named sections, then the request.
2. The answer has to fit a JSON schema. The API enforces that, and it is checked here again.
3. `check` says in sentences what cannot be right, such as a width that is more than the length. Then the model is asked once more, with these sentences.
4. What is still wrong is left out, so it stays "not known".

Two answers to the same question can therefore differ, but neither can have another form or break a check.

## What a model said stays a hypothesis

Whatever rests on the word of a model has its name in `said_by`, also if it only follows from it. `is_hypothesis` is then `True` for good. What the
Flanagan system expects to happen counts as a hypothesis too, whoever it is from. An observation
is added as `Evidence`, and `standing` follows from that: `open`, `agreed`, `disagreed` or `mixed`. Nobody can set it. All systems can be asked in one query:

```python
from kr_systems import SaidBy, StandingOf, Statement

said = variable(Statement, [*frames.hypotheses, *properties.hypotheses])
entity(said).where(SaidBy(statement=said) == "claude-haiku-5-5", StandingOf(statement=said) == "disagreed")
```

How each system gets its observations:

* The frames compare what they know with what was seen of several things, be it written by a person or said by a model. What a real robot saw gives the trust
  `SEEN`, a simulation `SIMULATED`, and anything that was seen otherwise `DOUBTED`. Everything within what was written as usual agrees with it. And `advisor.check` holds what they expected of one action against the world.
* The properties take in what is given to `properties.observe(thing, "fill_level", 0.5, source="simulation")`.
* The Flanagan system compares each event with its prediction while the action runs.

## What nobody has said

Every system goes through the same steps for whatever it is asked. The frames, the properties and the physics are asked about a thing (`FindsOut`):

```python
found = properties.find_out(thing="coffee mug", property_name="weight")
found.value, found.step, found.trust, found.because       # of a Mug, "worked out", GUESSED, and why
```

1. `LOOKED`: the world says so of this very thing, also if nobody knows what it is.
2. `TRIED`: it was learned earlier with `learn_by_acting`, such as by lifting it. That is kept as long as the system object.
   The physics also keeps it for the sort of thing, in its file.
3. `RECALLED`: it is stored for such things.
4. `WORKED_OUT`: it follows by rules, or from a more general kind: a coffee mug is a mug. The latter is never more than a guess.
   The properties and the physics also go by the families that the frames know, if they are in the same `BasicFacts`.
   A kind that only other systems know, such as a can, counts there with the size and weight that they tell.
5. `ASKED`: only now is a model asked, and only inside of `asking`. Its answer is kept, so the next time it is recalled.
6. `NOT_KNOWN`: then `found.trial` says what could be tried, and `found.affected_actions` where care is needed.

With a variable, `find_out` is a part of a query: `entity(thing).where(properties.find_out(thing=thing, property_name="weight").step == Step.NOT_KNOWN)`.

The Flanagan system, the causal one and the image schemas are asked about an action (`FindsOutActions`):

```python
found = causal.find_out(action="pick up the mug", object=mug)
found.value, found.step, found.taken_from       # the causal model of PickingUp, "worked out", "PickingUp"
```

1. `RECALLED`: the action is described itself. What the world says of the things, and how it went before, is part of that description.
2. `WORKED_OUT`: it goes by the closest action that is known, which is never more than a guess:
    1. the same words with one of the same things: "put the orange into the bowl" by "put an apple into a bowl",
    2. the general action that its verb names: "pick up the mug" by `PickingUp`,
    3. the same words with other things: "warm soup in a pan on the stove" by "warm milk in a pot on the stove".
3. `ASKED` and `NOT_KNOWN`: as above. Then `found.because` says why there is nothing.

`causal.understands_words_by = frames` lets the frames say what other verbs mean, so that "put the mug on the table" goes by `Placing`.
Several actions in one sentence are never taken for a single general one.
The coordinator asks in the same order. What a system takes over from a similar action is marked as a guess there, settles nothing by itself, and nothing is learned
about it. Of a thing that nobody has described it goes by the usual values of the more general kind.
`expect`, `model_of` and `imagine` stay strict: they only answer for what is described itself, and else ask or raise `NotDescribed`.

## Queries

A predicate is a class with named arguments that KRROOD evaluates inside of a query and can say in English, as CRAM's `SupportedBy(supported=..., supporting=...)`:

* `YesOrNo`: `IsFragile(thing=mug)`. It holds only if it is known to be so. `not_` turns that around. `== False` finds what is known not to be so, and
  `== None` what is not known.
* `ValueOf`: `WeightOf(thing=mug) < 0.5`. If the weight may be unknown, `WeightOf(thing=mug) != None` has to come first, since `<`, `>` and sorting are
  errors then, as in CRAM. `!= 0.5` also finds what is not known.
* What is asked about two things at once is a `Triple` of KRROOD, as it is.

`made(...)` makes such a class from a name, for systems whose predicates follow from what their objects have. `InUse` is what the predicates of a system go by.

## A new system

`examples/a_new_system.py` is a whole one in one file. In short:

1. Write its objects as dataclasses. What a model can say is a `Statement` with a field `said_by`.
2. Write a `Contract` for each sort of question: `subject`, `background`, `request`, `schema`, `read` and `check`.
3. Derive the system from `KnowledgeSystem`, with `stored`. Where something is missing and `self._asking` is set, call `self._asking.put(contract, about)`.
4. Write its predicates from `YesOrNo` and `ValueOf`.
5. Add it to `SYSTEMS` in `test/test_the_systems.py`, which checks that it keeps to all this.

What belongs to one system only stays there: its checks, its rules, what it reads from the world, its units and word lists. The frames also keep their vote between several
answers, since it depends on how their answers are built. If a second system needs it, it can move here.

## Run it

```bash
source /opt/cram-env.sh
pip install -e .
python examples/a_new_system.py       # needs no key
python -m pytest                      # needs anthropic, but no key
```

Each system names the core as something that it depends on, so it has to be installed. `cram-env/install_systems.sh` installs all of them at once.

## Facts about the world

`world_facts.py` has the one place where a system asks for facts about the world, without knowing any world. In a program that is the agent in [world-agent](world_agent.md). In a test it is `GivenFacts`, which only knows what the test gives it, and raises an error for anything else:

```python
world = GivenFacts()
world.give(question=IsWarm(thing=cup), holds=True, source=FactSource.NOTED)
world.ask(IsWarm(thing=cup), asked_by="properties").holds     # True
```
