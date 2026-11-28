"""
Tests of the orchestrator and the sub-agents below it.
"""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import the, variable

from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.subagents import SubAgentName

from .resolver_mimics import ActionWithADefaultChoice, CandidateBody, Side
from .resolver_queries import open_slots, reflected


# %% the sub-agents
def test_the_orchestrator_holds_one_subagent_per_subsystem():
    assert [subagent.name for subagent in Orchestrator().subagents] == list(
        SubAgentName
    )


# %% resolving slots
def test_the_open_slots_are_refused_naming_them_and_the_subagents(jug):
    query = the(ActionWithADefaultChoice)(
        source=variable(CandidateBody, [jug]), side=Side.LEFT, depth=...
    )
    orchestrator = Orchestrator()
    with pytest.raises(OpenSlotsUnresolved) as raised:
        orchestrator.slot_assignments(slots=reflected(query))
    assert raised.value.slot_paths == [slot.path for slot in open_slots(query)]
    assert raised.value.subagent_names == [
        subagent.name for subagent in orchestrator.subagents
    ]
