"""
Where NEEMs are recorded unless told otherwise.
"""

from __future__ import annotations

from llm_reasoner.neems.store import NeemEnvironmentVariable, NeemStore


# %% the database the environment names
def test_the_environment_names_the_database_neems_are_recorded_in(monkeypatch):
    database_url = "sqlite:///recorded.sqlite"
    monkeypatch.setenv(NeemEnvironmentVariable.DATABASE, database_url)

    assert NeemStore.from_environment() == NeemStore(database_url=database_url)


def test_no_neems_are_recorded_where_the_environment_names_no_database(monkeypatch):
    monkeypatch.delenv(NeemEnvironmentVariable.DATABASE, raising=False)

    assert NeemStore.from_environment() is None
