# kr_systems

Knowledge systems that tell a robot how to carry out an action with care, the coordinator that weighs what they say, a generative backend of KRROOD that fills open actions with it, and a planner on top.

```
goal ──► planner ──► one step at a time ─┐
single action ───────────────────────────┴─► language model backend ──► Coraplex and Giskard ──► robot
                                              (coordinator, knowledge systems, world agent)
```

## What is in it

What all parts share lies at the root of `kr_systems`, and everything else is in folders by purpose.

```
kr_systems/
├── *.py                      what all systems share: asking a model, hypotheses, predicates, facts
├── cram_interface/           the only place that imports the rest of CRAM
├── knowledge_systems/
│   ├── frames/               digital_twin/, coraplex/
│   ├── properties/           digital_twin/
│   ├── sensorimotor/         digital_twin/
│   ├── image_schemas/        digital_twin/
│   ├── causal/
│   └── physics/              digital_twin/, mujoco/
├── world/                    world_agent/, inner_world/
├── coordinator/              cram/ (action, systems, grasping, placing, reaching)
├── language_model_backend/
├── planner/                  goals/, table_setting/, plans/, execution/
├── cramera/                  what we decide, shown in CRAMERA
└── careful_execution/
```

| Folder | What it is for | More |
|---|---|---|
| root | asking a model, keeping what it says as a hypothesis, querying in EQL. A new system builds on `KnowledgeSystem` | [doc](doc/shared.md) |
| `cram_interface` | the classes of the digital twin, Coraplex, Giskard, cramph and segmind that we use | see below |
| `knowledge_systems/frames` | what is usual for things, places and actions | [doc](doc/frames.md) |
| `knowledge_systems/properties` | properties, dispositions and affordances of things | [doc](doc/properties.md) |
| `knowledge_systems/sensorimotor` | an action as a chain of motion phases, after Flanagan | [doc](doc/sensorimotor.md) |
| `knowledge_systems/image_schemas` | events as scenes of image schemas | [doc](doc/image_schemas.md) |
| `knowledge_systems/causal` | causal models: what if, why, and what to change | [doc](doc/causal.md) |
| `knowledge_systems/physics` | whether something slips, tips, spills or lands too hard | [doc](doc/physics.md) |
| `world/world_agent` | answers every question about the digital twin as it is now | [doc](doc/world_agent.md) |
| `world/inner_world` | tries the end of an action in a small MuJoCo copy of the world | [doc](doc/inner_world.md) |
| `coordinator` | brings the systems together for one step of a plan. `cram` connects it to them and to CRAM | [doc](doc/coordinator.md) |
| `language_model_backend` | the backend of KRROOD | [doc](doc/language_model_backend.md) |
| `planner` | from a goal to a plan that the robot carries out | [doc](doc/planner.md) |
| `cramera` | shows in the viewer CRAMERA what the backend decides | [doc](doc/cramera.md) |
| `careful_execution` | turns the advice into settings and actions of Coraplex | |

No knowledge system imports another one. Its folder `digital_twin` connects it to a world, and is only loaded when it is imported. The tests in `test/kr_systems_test` have the same folders.

## How it depends on CRAM

KRROOD is used everywhere, for queries, plans of facts, intervals, poses and colours. The root, the coordinator itself and the core of every knowledge system need nothing else of CRAM.

Whatever else needs the digital twin, Coraplex, Giskard, cramph or segmind imports it from `cram_interface`, and a test fails if a module imports them directly. If CRAM moves or renames a class, only `cram_interface` has to change. If it changes a field or a method of a class, the modules that use that field have to change too. What changes often and is used in several places, such as the level of a vessel, therefore has a class of ours there.

The pages in `doc` were written when each system was a folder of its own. They still name some experiments, results and folders that are not in this repository.

## Install

It is a member of the workspace, so `uv sync --active` in the root of the repository installs it with everything else. To ask Claude, it also needs the extra `claude`, which `uv sync --extra dev --active` brings along.

```python
from kr_systems.planner.execution.carrying_out import Reacher
from kr_systems.knowledge_systems.frames.digital_twin import Frames
```

What the frames learned can be kept in the database of CRAM. Its tables are generated, together with those of all other packages, by `python scripts/regenerate_all_orm.py`.

## Try it

The demos are in `demos`. Most need neither a robot nor a key, such as `python demos/causes/pour_and_spill.py`. `demos/table_setting/base_version/run.py` sets the table for two with a simulated PR2. It asks Claude for what it does not know yet, which costs money.

## Test

From the root of the repository, one system at a time:

```bash
pytest -n 4 --dist worksteal test/kr_systems_test/test_planner
```

No test asks a language model.
