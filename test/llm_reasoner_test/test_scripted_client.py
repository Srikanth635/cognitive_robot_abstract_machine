"""
Tests of the scripted language model client: it replays its answers in order and keeps
what it was asked.
"""

from __future__ import annotations

import pytest

from llm_reasoner.clients.base import CompletionRequest

from .scripted_client import ScriptedClient, ScriptExhausted


# %% fixtures
@pytest.fixture
def request_for_an_answer() -> CompletionRequest:
    return CompletionRequest(
        system_prompt="Answer with a number.",
        user_prompt="Which number?",
        answer_schema={},
    )


# %% replaying answers
def test_answers_are_replayed_in_the_order_given(request_for_an_answer):
    answers = [[1], [2]]
    client = ScriptedClient(answers=list(answers))
    replayed = [client.complete(request=request_for_an_answer) for _ in answers]
    assert replayed == answers


def test_every_request_is_kept(request_for_an_answer):
    client = ScriptedClient(answers=[[1]])
    client.complete(request=request_for_an_answer)
    assert client.requests == [request_for_an_answer]


def test_a_request_beyond_the_answers_given_is_refused(request_for_an_answer):
    client = ScriptedClient()
    with pytest.raises(ScriptExhausted) as raised:
        client.complete(request=request_for_an_answer)
    assert raised.value.completions_requested == len(client.requests)
