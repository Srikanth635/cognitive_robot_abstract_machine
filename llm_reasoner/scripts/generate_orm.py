"""
Generate the ORM interface of llm_reasoner, built on the one of coraplex: the runs of
actions in hypothetical worlds and what their reports hold.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

import coraplex.orm.ormatic_interface
from krrood.class_diagrams.utils import classes_of_package
from krrood.ormatic.custom_types import NumpyArrayType
from krrood.ormatic.ormatic import ORMatic

import llm_reasoner.inner_world
from llm_reasoner.inner_world.failure_details import (
    BodiesTooClose,
    CandidatesExhausted,
    FailureCause,
    FailureDetail,
    InfeasibleMotion,
    NodeEnding,
    SimulationTimeLimit,
    StalledTasks,
    TooCloseContact,
    UnfinishedNodes,
)
from llm_reasoner.inner_world.liquid import (
    Liquid,
    LiquidFilling,
    LiquidFlow,
    LiquidSample,
)
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.recorded_runs import RecordedRun
from llm_reasoner.inner_world.run_observations import DetectedEvent
from llm_reasoner.inner_world.trajectories import Trajectory


def generate_orm() -> None:
    """
    Generate the ORM classes of the recorded runs and of what they hold, and of nothing
    else of the package.
    """
    recorded_classes = {
        RecordedRun,
        ActionRunReport,
        FailureDetail,
        NodeEnding,
        FailureCause,
        StalledTasks,
        TooCloseContact,
        BodiesTooClose,
        InfeasibleMotion,
        SimulationTimeLimit,
        CandidatesExhausted,
        UnfinishedNodes,
        Trajectory,
        DetectedEvent,
        Liquid,
        LiquidFilling,
        LiquidSample,
        LiquidFlow,
    }
    ormatic = ORMatic.from_package(
        packages=[llm_reasoner.inner_world],
        ormatic_interface_dependencies=[coraplex.orm.ormatic_interface],
        ignored_classes=set(classes_of_package(llm_reasoner.inner_world))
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
