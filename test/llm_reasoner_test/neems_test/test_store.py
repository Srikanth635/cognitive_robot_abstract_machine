"""
Where NEEMs are recorded unless told otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_reasoner.neems.exceptions import NeemDatabaseHoldsNoFile
from llm_reasoner.neems.store import (
    NeemEnvironmentVariable,
    NeemStore,
    NeemStoreDirectory,
)


# %% the database the environment names
def test_the_environment_names_the_database_neems_are_recorded_in(monkeypatch):
    database_url = "sqlite:///recorded.sqlite"
    monkeypatch.setenv(NeemEnvironmentVariable.DATABASE, database_url)

    assert NeemStore.from_environment() == NeemStore(database_url=database_url)


def test_no_neems_are_recorded_where_the_environment_names_no_database(monkeypatch):
    monkeypatch.delenv(NeemEnvironmentVariable.DATABASE, raising=False)

    assert NeemStore.from_environment() is None


# %% where the mesh files are kept
def test_the_mesh_files_are_kept_beside_the_database_file(tmp_path: Path):
    store = NeemStore(database_url=f"sqlite:///{tmp_path / 'recorded.sqlite'}")

    assert store.kept_mesh_files.directory == (
        tmp_path / f"recorded_{NeemStoreDirectory.MESHES}"
    )


def test_a_database_in_memory_has_nowhere_to_keep_mesh_files():
    with pytest.raises(NeemDatabaseHoldsNoFile):
        NeemStore(database_url="sqlite:///:memory:").kept_mesh_files
