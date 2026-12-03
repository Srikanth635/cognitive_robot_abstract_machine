# Isaac Sim backend

Running the physics viewer's scenes and plans under NVIDIA Isaac Sim (PhysX) instead of
MuJoCo, the same way they run under MuJoCo today: in the same Python process, stepped in
lockstep with the controller.

## What exists

`semantic_digital_twin/adapters/multi_sim.py` separates a simulator-independent layer from
its only implementation, MuJoCo:

| Layer | Generic | MuJoCo | Isaac Sim |
| --- | --- | --- | --- |
| Write the world to a scene file | `MultiSimBuilder` | `MujocoBuilder` (MJCF) | `UsdBuilder` (`adapters/usd/builder.py`) |
| Load and step the scene | `physics_simulators.BaseSimulator` | `physics_simulators.mujoco_simulator.MujocoSimulator` | `physics_simulators.isaac_simulator.IsaacSimulator` |
| Keep world and simulator in step | `MultiSimSynchronizer` | `MujocoSynchronizer` | `IsaacSynchronizer` (`adapters/isaac/synchronizer.py`) |
| Tie the three together | `MultiSim` | `MujocoSim` | `IsaacSim` (`adapters/isaac/simulation.py`) |
| Record videos | | `MujocoVideoRecorder` (`adapters/mujoco_video_recording.py`) | `IsaacVideoRecorder` (`adapters/isaac/video_recording.py`) |
| Step at the pace of the clock | | `RealTimeMujocoSim` (`experiments/physics_viewer/paced_simulation.py`) | `RealTimeIsaacSim` (`experiments/physics_viewer/isaac/paced_simulation.py`) |
| View a scene and an action | `SteppedSceneViewer` | `PhysicsViewer` (`python -m experiments.physics_viewer`) | `IsaacPhysicsViewer` (`python -m experiments.physics_viewer.isaac`) |

The MuJoCo builder, synchronizer and simulation share `multi_sim.py`, which the rest of
CRAM imports; the Isaac ones are a package beside it, since importing Isaac Sim's modules
needs Isaac Sim installed and its application running.

`physics_simulators.isaac_application.IsaacApplication` holds the one Isaac Sim
application a process runs; every other Isaac module needs it started before it is
imported. As `MujocoSim` does, `IsaacSim` steps through `BaseSimulator.step`, one physics
step at a time, and then calls `render`; with a window the simulator's renderer is an
`IsaacRenderer`, which redraws Isaac Sim's window without stepping the physics again.
`IsaacSimulator` refuses to start on a simulation or render thread
(`physics_simulators.exceptions.SteppedOnAnotherThreadError`), since Isaac Sim steps only
on the thread that started it. It reads and writes joints and bodies with plain methods
rather than `MujocoSimulator`'s `@simulator_callback`s, since it is only stepped in
lockstep, and is tested on its own in `test/physics_simulators_test/test_isaac_simulator.py`.
The builder and synchronizer reuse `MujocoConnectionJoints` and `MujocoGeom`, whose drive
axes, servo controls and contact categories are not MuJoCo's alone.

The stepped API that coraplex and giskard use is not part of the generic layer:
`start_stepped_simulation` and `step_simulation` exist only on `MujocoSim`, and
`SteppedSimulationPacer.wait_for_standstill` reads servo positions through
`MujocoSimulator.get_actuators_lengths`. coraplex (`PhysicallySimulatedRobot`,
`GiskardExecutable`) and giskard (`SteppedSimulationPacer`) are typed to `MujocoSim`.

## Plan

1. **A stepped-simulation interface.** Declare what a controller needs from a physically
   simulated world (start stepped, step by a duration, read the servo positions) as an
   interface `MujocoSim` implements, and type coraplex and giskard against it. Behaviour
   under MuJoCo is unchanged; this is testable now.
2. **USD builder.** `IsaacBuilder(MultiSimBuilder)` writes the world as a USD stage with
   `pxr` (UsdGeom, UsdPhysics, PhysxSchema). Testable with `usd-core`, without Isaac.
3. **Isaac simulator.** `IsaacSimulator(BaseSimulator)` in `physics_simulators/isaac_simulator.py`
   loads the stage into Isaac Sim and steps PhysX; needs Isaac Sim (Python 3.12, 6.x).
4. **Isaac synchronizer and `IsaacSim(MultiSim)`**, implementing the interface of step 1.
5. **Physics viewer under Isaac**: the scenes and the action plans are reused; the window,
   pacing and simulation settings get an Isaac version. The grasps are tuned anew for PhysX.

## Mapping the world to USD

| World | USD / PhysX |
| --- | --- |
| `Body` | `Xform` with `UsdPhysics.RigidBodyAPI` (when it can move) and `MassAPI` from its inertial |
| `Box`, `Sphere`, `Cylinder` | `UsdGeom.Cube` (scaled), `Sphere`, `Cylinder` with `CollisionAPI` |
| `Mesh` | `UsdGeom.Mesh` with `CollisionAPI` and `MeshCollisionAPI` (convex hull, or decomposition for concave furniture) |
| A shape's `color` | `displayColor` and `displayOpacity`, one value for the whole shape |
| A `Mesh` coloured at its vertices | the same two, one value per vertex |
| A `Mesh` painted with an image | an `st` primvar, one place on the image per vertex, and a `UsdPreviewSurface` material under `/World/materials` reading the image, written beside the stage |
| `RevoluteConnection`, `PrismaticConnection` | `UsdPhysics.RevoluteJoint`, `PrismaticJoint`, limits from the degree of freedom |
| `FixedConnection` | `UsdPhysics.FixedJoint`, or the child under its parent's rigid body |
| `Connection6DoF` | a free rigid body, no joint |
| A degree of freedom shared by several joints (mimic) | `PhysxSchema.PhysxMimicJointAPI` |
| `PositionServo` gains | `UsdPhysics.DriveAPI`: stiffness, damping, max force |
| Robot | `UsdPhysics.ArticulationRootAPI` on its root |
| `GravityCompensation` | `PhysxForceAPI`: an upward acceleration of that fraction of gravity, in the world's frame |
| A collision shape's `ContactParameters` sliding friction | a material with `UsdPhysics.MaterialAPI` (static and dynamic friction) and `PhysxMaterialAPI` (the larger of two frictions counts), bound to the shape for physics |
| A collision shape's `ContactParameters` torsional friction | `PhysxCollisionAPI`'s minimum torsional patch radius, the torsional friction divided by the sliding friction |
| `MujocoLight` on a body | a `DistantLight` if directional, else a point `SphereLight` shaped into its cone, under the body's prim; strength from the brightest diffuse channel |
| `MujocoCamera` on a body | a `UsdGeom.Camera` under the body's prim, focal length from its vertical field of view, seeing from 1 cm |

USD angular joints are in degrees: limits, positions, and the stiffness and damping of an
angular drive are per degree, so radians are converted at the boundary.

## Status

- **Step 1 done.** `SteppedSimulation` (in `multi_sim.py`) declares
  `start_stepped_simulation`, `step_simulation` and `servo_positions`; `MujocoSim` implements
  it, and coraplex (`PhysicallySimulatedRobot`, `GiskardExecutable`) and giskard
  (`SteppedSimulationPacer`) depend on it instead of `MujocoSim`.
- **Step 2 done for what the demos need.** `UsdBuilder` (`adapters/usd/builder.py`) writes
  bodies, boxes, spheres, cylinders and meshes, revolute and prismatic joints for turning and
  sliding screw axis connections, fixed joints, free bodies, position and velocity servos as
  drives, and a servoed wheeled drive as a slide, a slide and a hinge through two light
  bodies of its own. The PR2 at the counter builds in
  under three seconds; written as `.usdc`, the scene is about 5 MB. The builder hands each
  part of the world to a writer of its own, all sharing one `WorldStage` (`usd/stage.py`):
  `BodyWriter` (`usd/bodies.py`), `SurfaceWriter` for how the shapes look
  (`usd/surfaces.py`), `FrictionWriter` and `ContactGroupWriter` (`usd/contacts.py`),
  `JointWriter` for joints, drives and articulations (`usd/joints.py`) and
  `AppearanceWriter` for cameras and lights (`usd/appearance.py`).
- **How shapes look.** A shape that is drawn takes the look its mesh states: the colours
  at its vertices, or the image it is painted with, as rough and as metallic as its
  material says; a mesh whose material names no image takes the material's colour, and
  every other shape its own `color`. Meshes painted alike share one material, and its
  image is written once, as a PNG in the builder's asset folder. A shape that only
  collides keeps one colour.
- **Articulations.** Moving bodies joined by joints are one articulation, hanging from an
  anchor fixed to the static body they stand on, with self-collisions off; a body on a
  single joint is one too, since Isaac Sim reads and drives joints only through
  articulations. The fixed joint to the static body carries `ArticulationRootAPI`, which
  gives the articulation a fixed base; on the anchor body instead, the base floated, held
  only by that joint, and with 10 g anchors the fancy doors pressed against their cabinet
  flipped or went NaN and the PR2 blew up when it turned. Written as separate rigid bodies,
  the PR2 drifted 4 m in 3 s.
  Since the first joint hangs from the anchor rather than from the static body, the
  articulation's topmost body is kept from colliding with that body by
  `UsdPhysics.FilteredPairsAPI`, as a joint keeps the bodies it joins apart; without it,
  Tracy's left shoulder rubbed on its mount and stopped 0.45 rad short of its set point.
- **Joints sharing a degree of freedom** (the PR2 gripper's fingers) mimic the joint named
  after it through `PhysxMimicJointAPI` (deprecated in Isaac Sim 6.0 for the Newton
  schema's mimic API, still read). Commanding only the right gripper's primary finger to
  0.436 rad brings all four finger joints to 0.437 rad. PhysX reads the gearing in the
  stage's units of both joints, so a sliding joint following a turning one, as the fancy
  doors' frames do, is geared in metres per degree.
- **Joint friction and contact categories.** A joint's dry friction, damping and armature
  become `PhysxJointAxisAPI` under the drive axis name (`angular`, `linear`; PhysX ignores
  the per-axis names), and its joint becomes part of an articulation, where PhysX applies
  them. The MuJoCo contact categories of the shapes become collision groups.
- **Friction of surfaces.** A collision shape that carries `ContactParameters` is bound,
  for physics, to a material stating its sliding friction as both static and dynamic
  friction; shapes stating the same friction share one material. The material has PhysX
  take the larger of the two frictions in a contact, as `ContactParameters` says a
  physics engine does. A shape carrying none is left to PhysX's default, 0.5; where it
  touches a shape that states a friction, the larger of that friction and 0.5 counts.
  Under Isaac Sim 6.0, a box stating 0.8 stays on a slope that needs 0.7 while the slope
  states nothing, and slides when neither states more than 0.6.
  A shape's torsional friction becomes the minimum torsional patch radius, the torsional
  friction divided by the sliding friction, so that the shape resists turning about a
  contact's normal however little it presses in; PhysX scales its plain torsional patch
  radius by how deep the shapes press into each other, which in a resting contact is
  hardly at all. Under Isaac Sim 6.0, a ball resting on the axis of a plate turned by
  0.8 rad stays put when it states no torsional friction and turns with the plate when it
  states 0.05.
- **Bodies with nothing to weigh.** A moving body with neither shapes nor an inertial gets
  the minimum mass and inertia the MuJoCo builder bounds bodies by (1 g, 1e-6 kg m²); 24
  bodies of the counter scene were massless to PhysX before, among them the PR2's camera
  frames.
- **Isaac Sim 6.0's own API**, checked in `isaac-cram-env`: an `Articulation` view of the
  PR2's root lists its 48 joints under the builder's joint names, reads positions and sets
  targets in radians and metres, and `SimulationManager.step` advances 2 s of the counter
  scene in about 4 s on the CPU.
- **The counter scene's furniture**, with fixed-base articulations: none of its 38 joints
  moves more than 0.1 mm in 3 s, as under MuJoCo, the fancy doors included, with no
  non-finite PhysX result. Dry friction reaches PhysX in newton metres: a hinge holds a flap
  whose weight turns it with half its friction, and lets one fall that turns it with twice.
- **Steps 3 and 4 done**: `IsaacApplication` (the one `SimulationApp` of the process) and
  `IsaacSimulator` in `physics_simulators`, `IsaacSynchronizer` and `IsaacSim(MultiSim,
  SteppedSimulation)` in `adapters/isaac`. The builder tags each prim with the id of its body and each driven
  joint with the degrees of freedom it measures and is commanded through, which is how the
  synchronizer finds them. As under MuJoCo, servoed joints keep the world's set point, and
  joints without a servo, a drive's odometry and free bodies are read back; the world puts
  a drive's odometry only when the simulation starts. PhysX starts a joint of an
  articulation where the stage states it, and at zero where the stage states nothing, so
  the builder states where the world holds every joint, and the synchronizer puts only the
  joints the world has moved since, and every free body, where the world has them.
- **What made the PR2 behave as under MuJoCo:**
  - gravity compensation: without it the torso servo stopped 17 mm below its set point;
  - a step of 1/200 s, which divides giskard's 10 ms tick; at 1/240 s a tick advanced 2
    steps, 8.3 ms, and the base controller overshot and diverged. `step_simulation` refuses
    a duration that is not a whole number of steps;
  - fixed-base articulations: with a floating base, turning the base blew the PR2 up.
- **Every physics viewer demo through `IsaacSim`**, headless, each in its scene, after 1 s
  of settling as the viewer does, against `MujocoSim` on the same plan: all 24 finish under
  both, with no non-finite value, the same simulated time within 0.4 s, the base where
  MuJoCo puts it within 3 mm, and the same mean servo error within 0.003.

  | Demo | Isaac Sim 6.0 | MuJoCo |
  | --- | --- | --- |
  | `raise_torso` | torso 0.2897 of 0.2904 | 0.2900 |
  | `pick_up_milk`, `move_and_pick_up_milk` | milk lifted 9.3, 9.6 cm | 9.5, 9.7 cm |
  | `place_milk`, `pick_and_place_milk`, `move_and_place_milk`, `transport_milk` | milk moved 19.8 to 19.9 cm along the counter | 18.8 to 19.4 cm |
  | `open_drawer`, `move_and_open_drawer` | drawer open 0.441 m | 0.447, 0.448 m |
  | `close_drawer` | drawer shut | shut |
  | `mix_in_bowl` | the whisk pushes the bowl 13.5 cm | 13.0 cm |
  | `pick_up_cube` (Tracy) | cube lifted 8.4 cm | 8.5 cm |

  `open_grippers`, `close_grippers`, `park_arms`, `move_arm`, `look_at_milk`,
  `face_the_cup`, `face_and_look_at_the_cup`, `go_to_the_counter`, `reach_for_milk`,
  `grasp_milk`, `pour_into_bowl` and `wipe_counter` move only the robot, and its joints and
  base end where MuJoCo's do.
- **A stage kept as its world is.** `UsdBuilder.put_stage_in_world_state` puts the stage
  the builder wrote last into the state its world is in now, in place, and saves it: where
  the bodies are, the bodies a wheeled drive's base moves through, the frames fixed joints
  hold their children by, where the joints are stated to be, and where the position
  servos aim; the frames of the joints are written at zero and do not change with the
  state. The world's structure must be as it
  was when the stage was written. A world written again to the file of a stage the process
  still has open is written into that stage, emptied first.
- **A stage already written.** `IsaacSim(world, written_stage=...)` loads the file of a
  stage `UsdBuilder` wrote from the world, or from one with the same entities, and writes
  none; the synchronizer finds the prims by the ids the builder left on them.
- **The device.** `IsaacSim(world, device=PhysicsDevice.CUDA)` has PhysX simulate on the
  GPU, which particles need; the CPU otherwise.
- **What the stage shows.** `IsaacSim(world, written_to_stage=...)` says what PhysX writes
  to the stage after every step: `WrittenToStage.EVERYTHING` by default, `PARTICLES` or
  `NOTHING`. The simulator sets it at every start, so a simulation inherits nothing from
  the one the process ran before; `IsaacSimulator.write_bodies_to_stage` writes the rigid
  bodies on request.
- **Not yet written:** rolling friction, which PhysX lacks, and how stiffly and how hard a
  contact resolves; cameras and lights that track their
  body rather than being fixed to it; the `Texture` of a box, sphere or cylinder, whose
  USD prims say nowhere how an image lies on them; a shape's `SurfaceFinish`.

## Checking a stage in Isaac Sim

Isaac Sim 6.0 is installed standalone in `~/isaacsim`, with its own Python 3.12. A stage
written in `new-cram-env` is checked with Isaac's Python, headless, started from a clean
environment so that neither ROS nor `new-cram-env` mixes into it:

```bash
env -i HOME=$HOME USER=$USER PATH=/usr/bin:/bin LANG=C.UTF-8 ~/isaacsim/python.sh SCRIPT.py
```

The first start builds Isaac's caches and takes a few minutes; later starts take seconds.

## Watching and recording a run

In `isaac-cram-env`, from a checkout whose packages are installed or first on
`PYTHONPATH`, the physics viewer's scenes and actions run under Isaac Sim as they do under
MuJoCo, with a camera to show first and a directory to record into:

```bash
python -m experiments.physics_viewer.isaac pr2_at_the_counter --action go_to_the_counter
python -m experiments.physics_viewer.isaac pr2_at_the_counter --action pick_up_milk --headless --duration 1.5 --record recordings/pick_up_milk
```

Both add light from every direction, and a sun where the world brings no lights of its
own (the kitchen scenes do not; the MJCF scenes do), and put up the cameras of
`experiments/physics_viewer/isaac/cameras.py`: three standing in the room, placed relative
to where the robot starts (behind it to the left and to the right, and beyond the counter
facing it), and one on the robot's default camera, looking where it looks with its field
of view. With a window, it shows one of them (the window's camera menu switches between
them); with `--record`, `IsaacVideoRecorder` takes a frame of every camera for each
twenty-fifth of a simulated second, through `IsaacSimulator.capture_rgb`, and the viewer
writes one video per camera and `player.html`, a page that plays the four in step, one at
a time or side by side, at 1, 2, 4 or 8 times speed.

## Open points

- CRAM and Isaac Sim run in one process in `isaac-cram-env`, a copy of `new-cram-env` with
  `isaacsim[all,extscache]==6.0.0.1` pip-installed; `typing_extensions` is raised to 4.16
  over Isaac Sim's pin of 4.12, which CRAM needs.
- `usd-core` (in semantic_digital_twin's `datasets` extra) for builder tests without Isaac;
  it must not be installed next to Isaac Sim, which ships its own USD.
- Tests that need Isaac Sim are skipped when it is not installed, so CI runs without it.
