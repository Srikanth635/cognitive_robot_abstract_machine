"""
Runs of actions in hypothetical worlds, kept in a database through the package's ORM
interface and read back.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from coraplex.robot_plans.actions.base import Action
from krrood.ormatic.data_access_objects.helper import to_dao
from krrood.ormatic.utils import create_engine
from semantic_digital_twin.world import World
from sqlalchemy import select
from sqlalchemy.orm import Session
from typing_extensions import Self

from llm_reasoner.inner_world.liquid import LiquidFilling
from llm_reasoner.inner_world.process_messages import ActionRunReport


# %% a run as it is kept
@dataclass(kw_only=True)
class RecordedRun:
    """
    An action run in a hypothetical world, with the world the hypothetical world started
    as, which the report refers to by ids.
    """

    started_at: datetime
    """
    When the action was sent to be run.
    """

    world: World
    """
    The world the hypothetical world started as: the mirror's, as it was spawned.
    """

    filling: LiquidFilling | None
    """
    The container of :attr:`world` filled with a liquid first; ``None`` for none.
    """

    action: Action
    """
    The action, its robot parts and objects those of :attr:`world`.
    """

    report: ActionRunReport
    """
    How the action went.
    """


# %% the store
class RunStoreEnvironmentVariable(StrEnum):
    """
    The environment variables that set up a store of runs.
    """

    DATABASE = "LLM_REASONER_RUN_DATABASE"
    """
    The URL of the database, such as ``sqlite:///runs.sqlite``.
    """


@dataclass(frozen=True, kw_only=True)
class RunStore:
    """
    A database of recorded runs.
    """

    database_url: str
    """
    Where the database is, such as ``sqlite:///runs.sqlite``.
    """

    @classmethod
    def from_environment(cls) -> Self | None:
        """
        :return: The store of the database :attr:`RunStoreEnvironmentVariable.DATABASE`
            names; ``None`` when it names none.
        """
        database_url = os.environ.get(RunStoreEnvironmentVariable.DATABASE)
        if not database_url:
            return None
        return cls(database_url=database_url)

    def record(self, *, run: RecordedRun) -> None:
        """
        Keep a run, creating the tables of runs first unless they are there.
        """
        from llm_reasoner.orm.ormatic_interface import Base

        engine = create_engine(self.database_url)
        Base.metadata.create_all(engine)
        with Session(engine) as session:
            session.add(to_dao(run))
            session.commit()

    def read_recorded_runs(self) -> list[RecordedRun]:
        """
        :return: The runs kept, in the order they were kept.
        """
        from llm_reasoner.orm.ormatic_interface import RecordedRunDAO

        with Session(create_engine(self.database_url)) as session:
            return [
                kept.from_dao()
                for kept in session.scalars(
                    select(RecordedRunDAO).order_by(RecordedRunDAO.database_id)
                )
            ]
