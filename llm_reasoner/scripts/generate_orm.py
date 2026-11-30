"""
Generate the ORM interface of llm_reasoner, built on the one of coraplex: the NEEMs and
what they record.
"""

from __future__ import annotations

import logging
from pathlib import Path

import coraplex.orm.ormatic_interface
import numpy as np
from krrood.class_diagrams.utils import classes_of_package
from krrood.ormatic.custom_types import NumpyArrayType
from krrood.ormatic.ormatic import ORMatic

import llm_reasoner.inner_world
import llm_reasoner.neems
from llm_reasoner.inner_world.action_trials import TriedAction, TriedPlan
from llm_reasoner.inner_world.failure_evidence import (
    BlockedJointLimit,
    BodyClearance,
    FailureEvidence,
    StalledTask,
)
from llm_reasoner.inner_world.physics_settings import (
    IsaacPhysicsSettings,
    MujocoPhysicsSettings,
    PhysicsSettings,
)
from llm_reasoner.inner_world.settling import (
    SettlingCheck,
    SettlingReport,
    UncommandedMotion,
)
from llm_reasoner.inner_world.situations import (
    DetectedEvent,
    HeldSituation,
    SimulatedRun,
    Situation,
    TimeSpan,
)
from llm_reasoner.neems.code_versions import CodeVersion
from llm_reasoner.neems.query_neems import QueryNeem, TrialNeem
from llm_reasoner.neems.trajectories import Trajectory


def generate_orm() -> None:
    """
    Generate the ORM classes of the NEEMs and of what they record, and of nothing else
    of the package.
    """
    recorded_classes = {
        QueryNeem,
        TrialNeem,
        TriedPlan,
        TriedAction,
        SimulatedRun,
        HeldSituation,
        Situation,
        DetectedEvent,
        TimeSpan,
        FailureEvidence,
        StalledTask,
        BlockedJointLimit,
        BodyClearance,
        Trajectory,
        CodeVersion,
        PhysicsSettings,
        MujocoPhysicsSettings,
        IsaacPhysicsSettings,
        SettlingCheck,
        SettlingReport,
        UncommandedMotion,
    }
    recorded_packages = [llm_reasoner.inner_world, llm_reasoner.neems]
    ormatic = ORMatic.from_package(
        packages=recorded_packages,
        ormatic_interface_dependencies=[coraplex.orm.ormatic_interface],
        ignored_classes={
            recorded_package_class
            for package in recorded_packages
            for recorded_package_class in classes_of_package(package)
        }
        - recorded_classes,
        type_mappings={np.ndarray: NumpyArrayType},
    )
    logging.getLogger("krrood").setLevel(logging.DEBUG)
    ormatic.make_all_tables()
    ormatic_interface_path = (
        Path(__file__).parents[1]
        / "src"
        / "llm_reasoner"
        / "orm"
        / "ormatic_interface.py"
    )
    with open(ormatic_interface_path, "w") as interface_file:
        ormatic.to_sqlalchemy_file(file=interface_file)


if __name__ == "__main__":
    generate_orm()
