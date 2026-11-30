"""
The errors of the NEEMs.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% the store
@dataclass(kw_only=True)
class NeemDatabaseHoldsNoFile(LLMReasonerError):
    """
    A store of NEEMs was given a database that is not a file, beside which the mesh
    files of its worlds could be kept.
    """

    database_url: str
    """
    The URL of the database.
    """

    def error_message(self) -> str:
        return f"the database {self.database_url} of the NEEMs is not a file"

    def suggest_correction(self) -> str:
        return "keep the NEEMs in a SQLite file, such as sqlite:///neems.sqlite"
