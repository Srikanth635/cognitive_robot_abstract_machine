"""
Generate the ORM interface of llm_reasoner, built on the one of coraplex: the NEEMs of
the queries to the inner world and what they record.
"""

from __future__ import annotations

import logging
from pathlib import Path

import coraplex.orm.ormatic_interface
from krrood.class_diagrams.utils import classes_of_package
from krrood.ormatic.ormatic import ORMatic

import llm_reasoner.inner_world
from llm_reasoner.inner_world.action_trials import TriedAction, TriedPlan
from llm_reasoner.inner_world.failure_evidence import (
    BlockedJointLimit,
    BodyClearance,
    FailureEvidence,
    StalledTask,
)
from llm_reasoner.inner_world.neems import QueryNeem, TrialNeem
from llm_reasoner.inner_world.situations import (
    DetectedEvent,
    HeldSituation,
    SimulatedRun,
    Situation,
    TimeSpan,
)


def generate_orm() -> None:
    """
    Generate the ORM classes of the NEEMs of the inner world, and of nothing else of the
    package.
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
    }
    ormatic = ORMatic.from_package(
        packages=[llm_reasoner.inner_world],
        ormatic_interface_dependencies=[coraplex.orm.ormatic_interface],
        ignored_classes=set(classes_of_package(llm_reasoner.inner_world))
        - recorded_classes,
        type_mappings={},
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
