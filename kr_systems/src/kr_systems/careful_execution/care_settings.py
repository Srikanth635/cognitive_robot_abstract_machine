"""
Turns the advice of the property system into settings that Coraplex already has.

It stands between the two: the property system says "gently", Coraplex has a field for the speed at which something is set down, and what
the one means for the other is written down here and nowhere else.  Neither the property system nor CRAM is changed or knows of this file.
It is given to Coraplex as plan transformations, which is the way that Coraplex offers for changing how a plan is carried out.

Four kinds of things are set: fields of an action (speeds, the angle and the height of pouring), goals of Giskard that the action has
made (how fast the hand turns), constraints that are added beside a motion (keep upright), and the distance that Giskard keeps from others.

A setting that the plan gives itself is never overwritten.  The numbers are our own first estimates.
"""

from __future__ import annotations

import dataclasses
import math
import typing
from dataclasses import dataclass, field

import numpy as np
import trimesh

from coraplex.datastructures.enums import PouringSide
from coraplex.plans.plan_transformation import ConfigurationTransformation, PlanTransformation
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.composite.transporting import TransportAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.mixins import OperatesGripper
from cramph.composites import Parallel
from cramph.node import StatechartNode
from giskardpy.motion_statechart.tasks.gripper import MovesGripperToConfiguration
from giskardpy.motion_statechart.tasks.align_planes import KeepHeldBodyUpright
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianOrientation, CartesianPose
from giskardpy.motion_statechart.weights import DefaultWeights
from semantic_digital_twin.collision_checking.collision_rules import AvoidCollisionBetweenGroups
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.knowledge_systems.frames.coraplex.designators import Designator
from kr_systems.careful_execution.leeway import Leeway
from kr_systems import Happening
from kr_systems.knowledge_systems.properties.actions import action_with
from kr_systems.knowledge_systems.properties.values import NotKnown
from kr_systems.knowledge_systems.properties.digital_twin import Properties
from kr_systems.knowledge_systems.properties.digital_twin.reading import can_be_asked_about
from kr_systems.careful_execution.what_happens import BOOK

SETTINGS: dict[tuple[str, str], dict[str, float]] = {
    ("fragile", "gently"): {
        "final_approach_cruise_linear_velocity": 0.1,
        "placing_cruise_linear_velocity": 0.05,
        "retract_cruise_linear_velocity": 0.1,
    },
    ("crushable", "gently"): {"max_grasp_closing_velocity": 0.02},
    ("spillable", "slowly"): {
        "lift_cruise_linear_velocity": 0.1,
        "transport_cruise_linear_velocity": 0.1,
        "placing_cruise_linear_velocity": 0.1,
    },
    ("tippable", "only let go when it stands"): {
        "max_release_opening_velocity": 0.05,
        "retract_cruise_linear_velocity": 0.1,
    },
}
"""Which fields a word of care stands for, by the disposition that it is said for, in m/s.  Where several say something of one field, the slowest counts."""

BY_THE_PLAN = {"upright"}
"""What is no number, and is seen to by :class:`KeepUprightInsteadOfParking` and :class:`KeepUprightWhileMoving`."""

TURNING: dict[tuple[str, str], float] = {("spillable", "slowly"): 0.4}
"""How fast the hand turns what it pours from, in rad/s.  Giskard takes 1.2 if nobody says anything."""

DISTANCE = {("fragile", "gently")}
"""What makes that something stays away from other things.  How far is a margin, see :mod:`leeway`."""

FILL_UP_TO = 0.9
"""Which part of a vessel may be full after pouring.  The advice says to stop well before the capacity."""

COUNTS_AS_FULL = 1.0
"""How full a source counts as if nobody has said it.  Less than expected may run out then, but never more."""

COUNTS_AS_USED = 2 / 3
"""The same for the vessel.  Whoever pours into something thinks that there is some room in it, so only a little is poured.  Our own estimate."""

HAND_AWAY = 0.02
"""How far the hand stays from what is fragile at most, in m.  It has to get close to what stands beside its goal."""


@dataclass
class Applied:
    """What the advice came to for one action, so that it can be looked at afterwards."""

    action: str
    thing: str
    said: list[str] = field(default_factory=list)
    settings: dict[str, float] = field(default_factory=dict)
    no_place: list[str] = field(default_factory=list)
    """Words of care that Coraplex has no setting for in this action."""


def words_of_care(properties: Properties, happenings: typing.Iterable[Happening], thing: IsGraspable) -> list[tuple[str, str]]:
    """What is to be minded when this happens to a thing, whatever the action is, as pairs of the disposition and the word."""
    handling = action_with("Handling", {"thing": frozenset(happenings)})
    return [(a.trait, str(c)) for a in properties.advice(handling, thing=thing) for c in a.care]


IN_HAND = (Happening.TAKEN, Happening.LIFTED, Happening.HELD)


def in_the_hand(action: Action) -> tuple[IsGraspable, frozenset[Happening]] | None:
    """What the arm of an action holds, or takes, during it, and all that happens to that in the action.  None if there is no such thing."""
    if not hasattr(action, "arm"):
        return None
    thing = next((each for each in BOOK.things(action, *IN_HAND) if isinstance(each, IsGraspable)), None)
    if thing is None:
        return None
    return thing, frozenset(each for each in Happening if thing in BOOK.things(action, each))


def is_carried(happenings: frozenset[Happening]) -> bool:
    """Whether the hand moves it about freely.  A handle is held too, but stays where it is attached."""
    return Happening.LIFTED in happenings or (Happening.HELD in happenings and Happening.TAKEN not in happenings)


@dataclass(kw_only=True)
class HandleWithCare(ConfigurationTransformation[Action]):
    """Sets the speeds of an action by what the thing in the hand is like."""

    properties: Properties
    report: list[Applied]
    leeway: Leeway = field(default_factory=Leeway)

    def is_applicable(self, *, plan_node: Action) -> bool:
        return in_the_hand(plan_node) is not None

    def apply(self, *, plan_node: Action) -> None:
        thing, happenings = in_the_hand(plan_node)
        said = words_of_care(self.properties, happenings, thing)
        applied = Applied(type(plan_node).__name__, str(thing.name.name), [f"{word} ({trait})" for trait, word in said])
        for pair in said:
            fitting = {k: v for k, v in SETTINGS.get(pair, {}).items() if getattr(plan_node, k, 0.0) is None}
            for name, value in fitting.items():
                applied.settings[name] = min(value, applied.settings.get(name, value))
            if pair[1] not in BY_THE_PLAN and not SETTINGS.get(pair):
                applied.no_place.append(f"{pair[1]} ({pair[0]})")
        for name, value in applied.settings.items():
            setattr(plan_node, name, value)
        self.report.append(applied)


@dataclass(kw_only=True)
class KeepUprightInsteadOfParking(PlanTransformation[TransportAction]):
    """
    Between picking up and placing, a transport parks all arms, the one that holds the thing as well, which turns the thing on its side.  If it has
    to stay upright, only the other arms are parked.  The drive after it keeps what is held upright anyway, and starts from there.
    """

    properties: Properties
    report: list[Applied]
    leeway: Leeway = field(default_factory=Leeway)

    def is_applicable(self, *, plan_node: TransportAction) -> bool:
        thing, _ = self._held(plan_node)
        return any(word == "upright" for _, word in words_of_care(self.properties, {Happening.HELD}, thing))

    def apply(self, *, plan_node: TransportAction) -> None:
        thing, arm = self._held(plan_node)
        _, _, park, _, _ = plan_node.nodes  # park, pick up, park, place, park
        others = [each for each in park.arms if each is not arm]
        plan_node.statechart.replace(node=park, replacement=ParkArmsAction(arms=others))
        self.report.append(Applied("TransportAction", str(thing.name.name), ["upright"], {"arms parked while holding": len(others)}))

    @staticmethod
    def _held(transport: TransportAction) -> tuple[IsGraspable, typing.Any]:
        place = Designator.of(transport.place)
        return place.field("place.graspable").value, place.field("place.arm").value


# Pouring ------------------------------------------------------------------------------------------


def annotation_of(body: Body) -> HasRootBody | None:
    """Pouring is given the body of a vessel, and properties are asked of what it is."""
    found = [
        each for each in body._world.semantic_annotations
        if isinstance(each, HasRootBody) and each.root is body and can_be_asked_about(type(each))
    ]  # fmt: skip
    return found[0] if found else None


def part_left(tilt: float, radius: float, height: float) -> float:
    """Which part of an upright cylinder, open at the top, is still full once it was tilted by this angle and has run out."""
    if tilt >= math.pi / 2:
        return 0.0
    across = np.linspace(-1, 1, 2001)
    wide = np.sqrt(1 - across**2)
    level = np.clip(height - radius * (1 + across) * math.tan(tilt), 0, height)
    return float((level * wide).sum() / (height * wide.sum()))


def tilt_to_leave(part: float, radius: float, height: float) -> float:
    """The angle at which just this part is left."""
    low, high = 0.0, math.pi / 2
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if part_left(middle, radius, height) > part else (low, middle)
    return high


@dataclass(kw_only=True)
class PourWhatFits(ConfigurationTransformation[PouringAction]):
    """
    Tilts the source only as far as the vessel has room, and holds it just above the rim, however tall the vessel is, and so that neither the
    source nor the hand touches the vessel on the way.  The source is taken as an upright cylinder that is open at the top.  If nobody knows how
    much is in the source or in the vessel, it is poured carefully: rather too little than too much, since more can still be poured afterwards.
    """

    properties: Properties
    report: list[Applied]
    leeway: Leeway = field(default_factory=Leeway)

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return self.leeway.keeps("room") and annotation_of(plan_node.target_container) is not None

    def apply(self, *, plan_node: PouringAction) -> None:
        self.leeway.changed.append(plan_node)
        vessel, source = self.properties.of(annotation_of(plan_node.target_container)), self.properties.of(plan_node.source_container)
        applied = Applied("PouringAction", str(plan_node.target_container.name.name))
        if self._is_default(plan_node, "tilt_angle"):
            if (tilt := self._tilt(source, vessel, applied)) is not None:
                plan_node.tilt_angle = applied.settings["tilt_angle"] = round(tilt, 3)
        if self._is_default(plan_node, "pour_height") and not any(isinstance(each, NotKnown) for each in (vessel.height, vessel.width, vessel.opening_width)):
            aside, height = self._beside_and_above(plan_node, vessel)
            plan_node.pour_side_offset = applied.settings["pour_side_offset"] = round(aside, 3)
            plan_node.pour_height = applied.settings["pour_height"] = round(height, 3)
        self.report.append(applied)

    @staticmethod
    def _is_default(action: PouringAction, name: str) -> bool:
        return getattr(action, name) == next(each.default for each in dataclasses.fields(action) if each.name == name)

    @staticmethod
    def _tilt(source: typing.Any, vessel: typing.Any, applied: Applied) -> float | None:
        if any(isinstance(each, NotKnown) for each in (source.capacity, vessel.capacity, source.width, source.height)):
            applied.no_place.append("how large it is is not known, so the angle stays")
            return None
        in_source, in_vessel = source.fill_level, vessel.fill_level
        if isinstance(in_source, NotKnown):
            in_source = COUNTS_AS_FULL
            applied.said.append("nobody knows how full the source is, so it counts as full")
        if isinstance(in_vessel, NotKnown):
            in_vessel = COUNTS_AS_USED
            applied.said.append("nobody knows how full the vessel is, so only a little is poured")
        inside, room = source.capacity.si * in_source, vessel.capacity.si * max(FILL_UP_TO - in_vessel, 0)
        applied.said.append(f"room for {room * 1e6:.0f} ml, {inside * 1e6:.0f} ml in the source")
        if inside <= room:
            return None
        return tilt_to_leave((inside - room) / source.capacity.si, source.width.si / 2, source.height.si)

    def _beside_and_above(self, action: PouringAction, vessel: typing.Any) -> tuple[float, float]:
        """
        How far to the side, and how high over the origin of the vessel, the hand is held: as low as it can be without the source or the hand
        touching the vessel while they turn, and so that the milk still falls into the opening.
        """
        world, hand = action.world, action.arm.end_effector
        source, target = action.source_container.root, action.target_container
        thing = source.combined_mesh.copy()
        thing.apply_transform(world.compute_forward_kinematics_np(root=hand.tool_frame, tip=source))
        points = thing.subdivide_to_size(0.02).vertices
        mouth = points[points[:, 2] > points[:, 2].max() - 0.005]
        fingers = [trimesh.transform_points(b.combined_mesh.convex_hull.vertices, world.compute_forward_kinematics_np(root=hand.tool_frame, tip=b))
                   for b in hand.bodies_with_collision if b is not source]  # fmt: skip
        points = np.vstack([points, *fingers])

        rim = target.combined_mesh.bounds[0][2] + vessel.height.si
        free, lip = self.leeway["beside"], self.leeway["lip"]
        inside = vessel.opening_width.si / 2 - self.leeway["off_the_middle"]
        from_the_left = action._effective_pour_side() == PouringSide.LEFT  # Coraplex turns the hand round and tilts it the other way then
        turned = []
        for angle in np.linspace(0, action.tilt_angle, 15):
            turn = trimesh.transformations.rotation_matrix(-angle if from_the_left else angle, [0, 1, 0])[:3, :3]
            if from_the_left:
                turn = np.diag([-1.0, -1.0, 1.0]) @ turn
            turned.append(turn)
        lips = mouth @ turned[-1].T
        lowest = lips[lips[:, 2].argmin()]
        away = math.sin(action.tilt_angle) * max(self._mouth_over_hand(action), 0.0)  # the distance to the side that Coraplex takes by itself
        best = None
        for aside in [action.pour_side_offset] if not self._is_default(action, "pour_side_offset") else np.arange(-0.03, 0.0601, 0.005):
            misses = max(math.hypot(lowest[0] - away - aside, lowest[1]) - inside, 0)
            height = rim + lip - lowest[2]
            if self.leeway["from_above"]:
                height = max(height, rim + free - points[:, 2].min())
            for turn in turned:
                at = points @ turn.T
                over = np.hypot(at[:, 0] - away - aside, at[:, 1]) < vessel.width.si / 2 + free
                if over.any():
                    height = max(height, rim + free - at[over, 2].min())
            rated = (round(misses, 3), round(height, 3), abs(aside))
            if best is None or rated < best[0]:
                best = rated, float(aside), float(height)
        return best[1:]

    @staticmethod
    def _mouth_over_hand(action: PouringAction) -> float:
        """As Coraplex works it out."""
        source = action.source_container.root
        low, high = source.combined_mesh.bounds
        hand_T_source = action.world.compute_forward_kinematics_np(root=action.arm.end_effector.tool_frame, tip=source)
        return float((hand_T_source @ [*((low + high) / 2)[:2], high[2], 1.0])[2])


@dataclass(kw_only=True)
class TurnSlowly(PlanTransformation[PouringAction]):
    """Coraplex has no field for how fast is poured, but the goals that Giskard gets for it have one."""

    properties: Properties
    report: list[Applied]
    leeway: Leeway = field(default_factory=Leeway)

    def is_applicable(self, *, plan_node: PouringAction) -> bool:
        return self._speed(plan_node) is not None

    def _speed(self, action: PouringAction) -> float | None:
        thing, happenings = in_the_hand(action)
        said = words_of_care(self.properties, happenings, thing)
        return min((TURNING[pair] for pair in said if pair in TURNING), default=None)

    def apply(self, *, plan_node: PouringAction) -> None:
        speed = self._speed(plan_node)
        for goal in [plan_node, *plan_node.descendants]:
            if isinstance(goal, (CartesianPose, CartesianOrientation)):
                goal.cruise_angular_velocity = speed
        self.report.append(Applied("PouringAction", str(plan_node.source_container.name.name), ["slowly (spillable)"], {"cruise_angular_velocity": speed}))


# While it is held ---------------------------------------------------------------------------------


def _moves_the_fingers(node: StatechartNode) -> bool:
    return any(isinstance(each, (MovesGripperToConfiguration, OperatesGripper)) for each in (node, *_below(node)))


def _below(node: StatechartNode) -> typing.Iterator[StatechartNode]:
    for each in getattr(node, "nodes", ()):
        yield each
        yield from _below(each)


def moves_while_held(action: Action, happenings: frozenset[Happening]) -> list[StatechartNode]:
    """
    The motions of an action during which the thing is in the hand: from where the hand has closed on it, if it does so in this action, up to where
    it opens, if it does.
    """
    nodes = list(action.nodes)
    fingers = [number for number, each in enumerate(nodes) if _moves_the_fingers(each)]
    first = fingers[0] + 1 if fingers and Happening.TAKEN in happenings else 0
    last = fingers[-1] if fingers and Happening.LET_GO in happenings else len(nodes)
    return [each for each in nodes[first:last] if isinstance(each, (CartesianPose, CartesianOrientation))]


@dataclass(eq=False, repr=False, kw_only=True)
class KeepThisUpright(KeepHeldBodyUpright):
    """
    Keeps one thing upright, also if only contact holds it, as in MuJoCo.

    Giskard's own knows only what hangs on the hand in the digital twin. If nothing does, it keeps the hand as it is, and a thing that sits
    crooked in the fingers stays crooked. Setting it down wants the thing itself straight, so the two work against each other.
    """

    body: Body
    """What is held."""

    def on_start(self) -> None:
        super().on_start()
        self._tool_T_held_body.change_tip(tip=self.body, world=self.context.world)


@dataclass(eq=False, repr=False, kw_only=True)
class KeepUprightOnTheWay(KeepThisUpright):
    """
    Keeps one thing upright as far as the movement beside it allows, and is never what that movement waits for.

    Lifting ends with a pose of the hand.  A thing that sits a little crooked in the fingers cannot be straight then, so one of the two would never
    be reached.
    """

    weight: float = DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE

    threshold: float = math.pi
    """However far it leans, it counts as done."""


@dataclass(kw_only=True)
class KeepUprightWhileMoving(PlanTransformation[Action]):
    """Adds the constraint of Giskard that keeps a held body upright beside every motion of an action during which the hand carries it."""

    properties: Properties
    report: list[Applied]
    leeway: Leeway = field(default_factory=Leeway)

    def is_applicable(self, *, plan_node: Action) -> bool:
        found = in_the_hand(plan_node)
        if found is None or not is_carried(found[1]):
            return False
        return self.leeway.keeps("upright") and any(word == "upright" for _, word in words_of_care(self.properties, found[1], found[0]))

    def apply(self, *, plan_node: Action) -> None:
        self.leeway.changed.append(plan_node)
        thing, happenings = in_the_hand(plan_node)
        moves = moves_while_held(plan_node, happenings)
        weight = DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE if self.leeway["upright"] else DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE
        for move in list(moves):
            about = {"body": thing.root, "root_link": plan_node.world.root, "end_effector": plan_node.arm.end_effector}
            is_goal_of_the_hand = Happening.SET_DOWN not in happenings  # only what is set down has a pose of its own to reach
            beside = KeepUprightOnTheWay(**about) if is_goal_of_the_hand else KeepThisUpright(**about, weight=weight.value)
            both = Parallel(nodes=[move])
            move.statechart.replace(node=move, replacement=both)
            both.add_node(node=beside)
        self.report.append(Applied(type(plan_node).__name__, str(thing.name.name), ["upright"], {"motions kept upright": len(moves)}))


@dataclass(kw_only=True)
class KeepAwayFromOthers(PlanTransformation[Action]):
    """
    While something is taken, held or put down, Coraplex lets the hand and what it holds touch everything, because they have to touch
    the thing and what it is put on.  This keeps what is held away from everything else if it is fragile, and the hand and what is held
    away from everything that is fragile, and a little less far away from everything else that can be moved, since that is knocked over or pushed off
    otherwise.  Where a goal itself is closer to something, only as far as the goal allows, so that it can still be
    reached.  Giskard gives up a motion that touches what it is to keep away from.
    """

    properties: Properties
    report: list[Applied]
    leeway: Leeway = field(default_factory=Leeway)

    def is_applicable(self, *, plan_node: Action) -> bool:
        return self.leeway.keeps("touch") and in_the_hand(plan_node) is not None

    def apply(self, *, plan_node: Action) -> None:
        self.leeway.changed.append(plan_node)
        thing, happenings = in_the_hand(plan_node)
        is_taken, is_set_down = Happening.TAKEN in happenings, Happening.SET_DOWN in happenings
        applied = Applied(type(plan_node).__name__, str(thing.name.name), ["gently (fragile)"])
        held_is_fragile, robot = self._is_fragile(thing.root), set(plan_node.robot.bodies)
        hand = [each for each in plan_node.arm.end_effector.bodies_with_collision if each is not thing.root]
        around = [each for each in plan_node.world.bodies_with_collision if each is not thing.root and each not in robot]
        fragile = [each for each in around if self._is_fragile(each)]
        loose = [each for each in around if each not in fragile and self._is_loose(each)] if self.leeway.keeps("knock") else []
        minded = [*fragile, *loose]
        near = {}
        if not is_taken and thing.root.parent_connection.parent is plan_node.arm.end_effector.tool_frame:
            near = {other: room for other, room, _ in self._at_the_goals(plan_node, thing.root, hand, minded)}
        for other in minded:
            distance = max(min(self.leeway["distance" if other in fragile else "loose"], HAND_AWAY, near.get(other, 1.0) - 0.005), 0.002)
            self._keep_apart(plan_node, hand, [other], distance)
            applied.settings[f"hand away from {other.name.name}"] = round(distance, 3)
        if not is_taken:
            for other, room, below in self._at_the_goals(plan_node, thing.root, [thing.root], around if held_is_fragile else minded):
                distance = min(self.leeway["loose" if other in loose and not held_is_fragile else "distance"], room - 0.005)
                if distance <= 0.002:
                    if below and is_set_down or other not in minded:
                        continue  # it is put on this, or right beside it
                    distance = 0.002
                self._keep_apart(plan_node, [thing.root], [other], distance)
                applied.settings[f"away from {other.name.name}"] = round(distance, 3)
        if applied.settings:
            self.report.append(applied)

    @staticmethod
    def _thing(action: Action) -> IsGraspable:
        return in_the_hand(action)[0]

    def _is_fragile(self, body: Body) -> bool:
        annotation = annotation_of(body)
        return annotation is not None and self.properties.of(annotation).fragile == True and any(
            pair in DISTANCE for pair in words_of_care(self.properties, {Happening.HELD}, annotation)
        )  # fmt: skip

    def _is_loose(self, body: Body) -> bool:
        annotation = annotation_of(body)
        return annotation is not None and self.properties.of(annotation).movable == True  # fmt: skip

    @staticmethod
    def _keep_apart(action: Action, these: list[Body], those: list[Body], distance: float) -> None:
        """Also for the actions inside, such as grasping in picking up, since each of them allows the hand to touch everything anew."""
        for each in [action, *action.descendants]:
            if isinstance(each, Action) and each.temporary_collision_rules:
                each.temporary_collision_rules.append(
                    AvoidCollisionBetweenGroups(buffer_zone_distance=distance, body_group_a=these, body_group_b=those)
                )

    @staticmethod
    def _goals(action: Action, held: Body) -> list[np.ndarray]:
        """Where the thing is to be, in the world."""
        world = action.world
        if Happening.SET_DOWN in in_the_hand(action)[1]:
            return [world.transform(spatial_object=action.goal_pose.to_coordinate_change(), target_frame=world.root).to_np()]
        hand_T_held = world.compute_forward_kinematics_np(root=action.arm.end_effector.tool_frame, tip=held)
        hands = [each.goal_pose for each in action.nodes if isinstance(each, CartesianPose)]
        return [world.transform(spatial_object=each.to_coordinate_change(), target_frame=world.root).to_np() @ hand_T_held for each in hands]

    def _at_the_goals(
        self, action: Action, held: Body, moved: list[Body], others: list[Body]
    ) -> typing.Iterator[tuple[Body, float, bool]]:
        """What is around the goals, how far it is from what is moved there (the held thing, or the hand with it), and whether that stands on it."""
        there = []
        for goal in self._goals(action, held):
            for body in moved:
                mesh = body.combined_mesh.copy()
                mesh.apply_transform(goal @ action.world.compute_forward_kinematics_np(root=held, tip=body))
                there.append(mesh)
        for body in others:
            mesh = body.combined_mesh.copy()
            mesh.apply_transform(body.global_transform.to_np())
            low, high = mesh.bounds
            if all(np.linalg.norm(np.maximum(np.maximum(low - each.bounds[1], each.bounds[0] - high), 0)) > 0.55 for each in there):
                continue
            manager = trimesh.collision.CollisionManager()
            manager.add_object("other", mesh)
            yield body, min(float(manager.min_distance_single(each)) for each in there), high[2] <= min(each.bounds[0][2] for each in there) + 0.005


def those_with_known_room_first(properties: Properties, vessels: typing.Iterable[HasRootBody]) -> list[HasRootBody]:
    """For a plan that leaves open into what to pour: where nobody knows how full something is comes last."""
    return sorted(vessels, key=lambda each: isinstance(properties.of(each).fill_level, NotKnown))


def all_care(properties: Properties, report: list[Applied], leeway: Leeway | None = None) -> list[PlanTransformation]:
    """Everything that this file can do, to be given to :class:`~coraplex.plans.plan_transformation.PlanRewriting`."""
    kinds = (HandleWithCare, PourWhatFits, KeepUprightInsteadOfParking, KeepUprightWhileMoving, KeepAwayFromOthers, TurnSlowly)
    leeway = leeway or Leeway()
    return [kind(properties=properties, report=report, leeway=leeway) for kind in kinds]
