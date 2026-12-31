"""
Tries the end of an action in a small copy of the world with forces, before the robot
does it.
"""

from __future__ import annotations

from kr_systems.world.inner_world.carrying import CarriedOver, put_outcome_into
from kr_systems.world.inner_world.facts import Facts, LikelyValue
from kr_systems.world.inner_world.motion import MotionRecorder, RecordedMotion
from kr_systems.world.inner_world.planning import ActionTrialWithForces
from kr_systems.world.inner_world.predicates import (
    FellDown,
    MovedBy,
    TippedOver,
    WasTouched,
    WentWell,
)
from kr_systems.world.inner_world.scene import BodyInScene, Role, Scene, Setting
from kr_systems.world.inner_world.selecting import IsNearTheWay, Selection, Way
from kr_systems.world.inner_world.store import Tolerance, TrialStore
from kr_systems.world.inner_world.system import InnerWorld, Verdict
from kr_systems.world.inner_world.trial import PutDownTrial, Purpose, ThingInTrial
