"""
Fixtures shared by the tests of llm_reasoner.
"""

from __future__ import annotations

import pytest

from .resolver_mimics import CandidateBody


# %% bodies a query chooses among
@pytest.fixture
def jug() -> CandidateBody:
    return CandidateBody(name="jug")


@pytest.fixture
def pot() -> CandidateBody:
    return CandidateBody(name="pot")
