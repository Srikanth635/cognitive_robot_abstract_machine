# kr_systems

Knowledge systems that tell a robot how to carry out an action with care, the coordinator that weighs what they say, a generative backend of KRROOD that fills open actions with it, and a planner on top.

```
goal ──► planner ──► one step at a time ─┐
single action ───────────────────────────┴─► language model backend ──► Coraplex and Giskard ──► robot
                                              (coordinator, knowledge systems, world agent)
```

## What is in it

| Package in `kr_systems` | What it is for | More |
|---|---|---|
| `knowledge_core` | what all systems have in common: asking a model, keeping what it says as a hypothesis, querying in EQL | [doc](doc/knowledge_core.md) |
| `minsky_oo`, `minsky_sdt`, `minsky_coraplex` | frames: what is usual for things, places and actions; with the digital twin; with Coraplex | [doc](doc/minsky_oo.md) |
| `properties_oo`, `properties_sdt` | properties, dispositions and affordances of things | [doc](doc/properties_oo.md) |
| `sensorimotor_oo`, `sensorimotor_sdt` | an action as a chain of motion phases, after Flanagan | [doc](doc/sensorimotor_oo.md) |
| `image_schemas_oo`, `image_schemas_sdt` | events as scenes of image schemas | [doc](doc/image_schemas_oo.md) |
| `causal_oo`, `causal_krrood` | causal models: what if, why, and what to change | [doc](doc/causal_oo.md) |
| `physics_oo`, `physics_sdt`, `physics_mujoco` | whether something slips, tips, spills or lands too hard | [doc](doc/physics_oo.md) |
| `world_agent` | answers every question about the digital twin as it is now | [doc](doc/world_agent.md) |
| `inner_world` | tries the end of an action in a small MuJoCo copy of the world | [doc](doc/inner_world.md) |
| `coordinator_oo`, `coordinator_sdt` | brings the systems together for one step of a plan | [doc](doc/coordinator_oo.md) |
| `language_model_backend` | the backend of KRROOD | [doc](doc/language_model_backend.md) |
| `planner_sdt` | from a goal to a plan that the robot carries out | [doc](doc/planner_sdt.md) |
| `coraplex_care`, `coraplex_flanagan` | turn the advice into settings and actions of Coraplex | |

The pages in `doc` were written when each system was a folder of its own. They still name some experiments, results and folders that are not in this repository.

## Install

It is a member of the workspace, so `uv sync --active` in the root of the repository installs it with everything else. To ask Claude, it also needs the extra `claude`, which `uv sync --extra dev --active` brings along.

```python
from kr_systems.planner_sdt.carrying_out import Reacher
from kr_systems.minsky_sdt import Frames
```

What the frames learned can be kept in the database of CRAM. Its tables are generated, together with those of all other packages, by `python scripts/regenerate_all_orm.py`.

## Try it

The demos are in `demos`. Most need neither a robot nor a key, such as `python demos/causes/pour_and_spill.py`. `demos/table_setting/base_version/run.py` sets the table for two with a simulated PR2. It asks Claude for what it does not know yet, which costs money.

## Test

From the root of the repository, one system at a time:

```bash
pytest -n 4 --dist worksteal test/kr_systems_test/test_planner_sdt
```

No test asks a language model.
