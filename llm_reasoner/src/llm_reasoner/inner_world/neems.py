"""
The NEEMs of a query to the inner world: one of the query, holding the believed world it
was asked in, and one of every plan tried for it, each starting from that world; stored
in a database through the ORM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from coraplex.robot_plans.actions.base import Action
from krrood.ormatic.data_access_objects.helper import to_dao
from krrood.ormatic.utils import create_engine
from semantic_digital_twin.world import World
from sqlalchemy import select
from sqlalchemy.orm import Session

from llm_reasoner.inner_world.action_trials import TriedPlan


# %% the NEEMs
@dataclass(kw_only=True)
class TrialNeem:
    """
    The NEEM of a plan tried for a query, from the believed world of the query on.
    """

    trial_round: int
    """
    The round of the query the plan was tried in, counted from one.
    """

    actions: list[Action]
    """
    The actions of the plan, with the parameters they were tried with.
    """

    reason: str
    """
    Why the plan was tried with these parameters.
    """

    tried_plan: TriedPlan
    """
    How the plan went.
    """


@dataclass(kw_only=True)
class QueryNeem:
    """
    The NEEM of a query to the inner world, the parent of the NEEMs of the plans tried
    for it.
    """

    started_at: datetime
    """
    When the query was asked.
    """

    believed_world: World
    """
    The believed world the query was asked in, which every plan tried starts from.
    """

    trials: list[TrialNeem] = field(default_factory=list)
    """
    The NEEMs of the plans tried for the query, in the order they were tried.
    """


# %% storing them
@dataclass(frozen=True, kw_only=True)
class NeemStore:
    """
    A database of the NEEMs of queries to the inner world.
    """

    database_url: str
    """
    Where the database is, such as ``sqlite:///neems.sqlite``.
    """

    def create_tables(self) -> None:
        """
        Creates the tables of the NEEMs in the database, unless they are there.
        """
        from llm_reasoner.orm.ormatic_interface import Base

        Base.metadata.create_all(create_engine(self.database_url))

    def record(self, *, neem: QueryNeem) -> None:
        """
        Stores the NEEM of a query, with the NEEMs of the plans tried for it.
        """
        self.create_tables()
        with Session(create_engine(self.database_url)) as session:
            session.add(to_dao(neem))
            session.commit()

    def read_query_neems(self) -> list[QueryNeem]:
        """
        :return: The NEEMs of the queries stored, in the order they were stored.
        """
        from llm_reasoner.orm.ormatic_interface import QueryNeemDAO

        with Session(create_engine(self.database_url)) as session:
            return [
                stored.from_dao()
                for stored in session.scalars(
                    select(QueryNeemDAO).order_by(QueryNeemDAO.database_id)
                )
            ]
