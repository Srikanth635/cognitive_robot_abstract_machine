# The language model backend

A generative backend of KRROOD, as the probabilistic one is. It gets an action with open values and offers fully specified actions, the best first. For a plan it behaves as its siblings do. Only the source of the values differs.

```python
backend = LanguageModelBackend(robot=robot, coordinator=coordinator, model=model)
context.require_extension(extension_type=StatementGrounding).query_backend = backend

put_away = a(PlaceAction)(graspable=milk, arm=variable(Arms, domain=[Arms.LEFT]), goal_pose=...)
```

`Coordinator` and `model` are the ones from `coordinator-system`. Without a model, only what the knowledge systems know themselves and what was kept from earlier runs counts.

Two calls are optional:

| Call | What it adds |
|---|---|
| `backend.join(executor=executor)` | The careful ways (keep upright, let go only on contact, stay away from neighbours, stop pouring at a level), and what is learned after each step |
| `backend.think_ahead(plan=plan)` | The language model is asked before the robot starts. Right before each step only the world is looked at again |

## What it does with a value

| In the statement | What the backend does |
|---|---|
| A fixed value | Nothing |
| A list of candidates | Orders them and leaves out what warnings speak against, but never adds one |
| Open with `...`, or a speed that is not mentioned | Finds values itself |

Conditions in `where` always hold. They are checked with the original statement.

| Situation | What happens |
|---|---|
| Harmless, and nobody can decide | It is left to CRAM, or to one of the `others`, and marked "passed on" |
| A warning of damage | That option is left out. If none is left, the step stops |
| Nobody knows whether there is a risk | It goes on, and the value is marked with `is_risk_known=False` |
| The robot failed, and something is damaged | This step ends. The plan decides what follows |

If physics, properties or causes break, the values are as careful as can be, their basis is `PRECAUTION`, and `is_risk_known` is False. Right
before each step, warnings, speeds and limits are renewed, see "If a system breaks that could have warned" in the README of the coordinator.

What is spilled counts as damage, just as what is broken does. To stop means to offer nothing more, as the probabilistic backend does when it runs out.

## What it can be asked

```python
value = variable(ResolvedValue, domain=backend.memory.values)
entity(value).where(value.basis == Basis.OPEN_HYPOTHESIS, value.action == PlaceAction)

stop = variable(Stop, domain=backend.memory.stops)
entity(stop).where(stop.reason == StopReason.RISK_OF_DAMAGE)
```

`Basis` says what a value rests on: given, measured, known (a knowledge system says so, with no language model behind it), supported, open or doubted hypothesis, passed on, or default.

## What it learns from a try

Whoever tries a candidate in MuJoCo before the robot does it says how it went with `backend.learn_from_try(thought=..., worked=..., source=..., causes=...)`.
If the backend carries the plan out in MuJoCo itself, it does that on its own after every failed attempt. What did not work is decided anew, and holds for
all candidates that are still to come. How that works, and how much one failure counts, is in "If a try has failed" in the coordinator's README.

In MuJoCo, the hand closes as fast and presses as hard as was decided, also if the backend carries out the plan itself.

## The parts

| File | What is in it |
|---|---|
| `backend.py` | What KRROOD asks, the order of the candidates, and what the copies in the trials share |
| `statements.py` | Reading a statement: what is given, listed and open |
| `filling.py` | One way for every action: what a field holds (a grasp, a place, a thing, an arm) says how it is filled, and what happens to the things says which of them is in the hand |
| `listed_poses.py` | Listed standing positions and orientations, in turns |
| `thinking.py` | The coordinator's ranking for one statement, and the reason to stop |
| `carrying_out.py`, `damage.py` | What is watched while the robot moves, and what is damaged afterwards |
| `values.py` | The memory that can be asked |

## Limits

- No action has a filling of its own any more. An action of which nobody has written down what happens to the things (`knowledge_core.happenings`, `coraplex-comparison/what_happens.json`) is filled by its fields alone. If a field stays open, the step stops with the reason.
- CRAM looks one step ahead only. A thing can be picked up with an arm that cannot reach the next place well.
- The physics system gives the coordinator fixed bounds for speeds and distances, see its README. How hard the fingers press has no parameter in
  CRAM's actions. It is decided as well, but only has an effect in MuJoCo, and not on a real robot. If no press can hold the thing without
  breaking it, the step stops.
- What the coordinator has in `listeners`, such as the inner world, looks at the plans of the backend too and has no say in them. See "The inner
  world looks on" in the coordinator's README.
- Damage is noticed only as far as the digital twin shows it. The simulation has no forces, so nothing slips or breaks in it.

## Tests

`pytest test` in CRAM's environment. No language model is asked. `test_with_physics.py` checks that a bound from physics
stands in the offered action and is a hypothesis if a model estimated what it rests on. `test_beside_its_siblings.py` runs the same statements with CRAM's own backend and the probabilistic one.
