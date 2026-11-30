"""
The database the NEEMs are kept in, through the package's ORM interface.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.ormatic.data_access_objects.helper import to_dao
from krrood.ormatic.utils import create_engine
from sqlalchemy import make_url, select
from sqlalchemy.orm import Session
from typing_extensions import TYPE_CHECKING, Self

from llm_reasoner.neems.exceptions import NeemDatabaseHoldsNoFile
from llm_reasoner.neems.mesh_files import KeptMeshFiles

if TYPE_CHECKING:
    from llm_reasoner.neems.query_neems import QueryNeem


# %% the store
class NeemEnvironmentVariable(StrEnum):
    """
    The environment variables that choose where NEEMs are kept.
    """

    DATABASE = "LLM_REASONER_NEEM_DATABASE"
    """
    The database every query is recorded in unless told otherwise, as a SQLAlchemy URL
    such as ``sqlite:///neems.sqlite``; none is recorded when it is not set.
    """


class NeemStoreDirectory(StrEnum):
    """
    The directories a store keeps beside its database file, by the suffix of their
    name after the database's.
    """

    MESHES = "meshes"
    """
    The mesh files of the stored worlds that lived only as long as their process.
    """


@dataclass(frozen=True, kw_only=True)
class NeemStore:
    """
    A database of the NEEMs of queries to the inner world.
    """

    database_url: str
    """
    Where the database is, such as ``sqlite:///neems.sqlite``.
    """

    @classmethod
    def from_environment(cls) -> Self | None:
        """
        :return: The store of the database :attr:`NeemEnvironmentVariable.DATABASE`
            names, ``None`` when it names none.
        """
        database_url = os.environ.get(NeemEnvironmentVariable.DATABASE)
        if not database_url:
            return None
        return cls(database_url=database_url)

    @property
    def kept_mesh_files(self) -> KeptMeshFiles:
        """
        The mesh files of the stored worlds kept beside the database file.

        :raises NeemDatabaseHoldsNoFile: If the database is not a file.
        """
        database = make_url(self.database_url).database
        if not database or database == ":memory:":
            raise NeemDatabaseHoldsNoFile(database_url=self.database_url)
        path = Path(database)
        return KeptMeshFiles(
            directory=path.parent / f"{path.stem}_{NeemStoreDirectory.MESHES}"
        )

    def create_tables(self) -> None:
        """
        Creates the tables of the NEEMs in the database, unless they are there.
        """
        from llm_reasoner.orm.ormatic_interface import Base

        Base.metadata.create_all(create_engine(self.database_url))

    def record(self, *, neem: QueryNeem) -> None:
        """
        Stores the NEEM of a query, with the NEEMs of the plans tried for it and the
        mesh files of its believed world that would not outlive this process.
        """
        self.kept_mesh_files.keep(world=neem.believed_world)
        self.create_tables()
        with Session(create_engine(self.database_url)) as session:
            session.add(to_dao(neem))
            session.commit()

    def read_query_neems(self) -> list[QueryNeem]:
        """
        :return: The NEEMs of the queries stored, in the order they were stored, their
            meshes reading the files kept for them.
        """
        from llm_reasoner.orm.ormatic_interface import QueryNeemDAO

        self.kept_mesh_files.register_as_mesh_file_source()
        with Session(create_engine(self.database_url)) as session:
            return [
                stored.from_dao()
                for stored in session.scalars(
                    select(QueryNeemDAO).order_by(QueryNeemDAO.database_id)
                )
            ]
