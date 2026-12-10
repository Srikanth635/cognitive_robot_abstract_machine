"""
Why a trial a model asks for in a hypothetical world is refused before anything runs.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.rejection import Rejection


# %% an action stated wrongly
@dataclass(frozen=True, kw_only=True)
class UnknownActionKind(Rejection):
    """
    No kind of action has the name given.
    """

    kind_name: str
    """
    The name given.
    """


@dataclass(frozen=True, kw_only=True)
class ActionKindNotTriable(Rejection):
    """
    The kind requires a field whose value no model can state yet.
    """

    kind_name: str
    """
    The name of the kind.
    """


@dataclass(frozen=True, kw_only=True)
class UnknownActionFields(Rejection):
    """
    Values are given for fields the kind does not have.
    """

    kind_name: str
    """
    The name of the kind.
    """

    field_names: list[str]
    """
    The names given that name no field of the kind.
    """

    known_field_names: list[str]
    """
    The names of the fields of the kind.
    """


@dataclass(frozen=True, kw_only=True)
class MissingActionFields(Rejection):
    """
    No value is given for fields the kind requires.
    """

    kind_name: str
    """
    The name of the kind.
    """

    field_names: list[str]
    """
    The names of the fields left out.
    """


# %% a trial asked for wrongly
@dataclass(frozen=True, kw_only=True)
class FillingNotAContainer(Rejection):
    """
    The liquid is to fill something that is no body of the believed world.
    """

    handle: str
    """
    The handle given for the container.
    """


@dataclass(frozen=True, kw_only=True)
class UnknownTrial(Rejection):
    """
    No trial has the number given.
    """

    trial_number: int
    """
    The number given.
    """

    trial_count: int
    """
    How many trials were run, numbered from 1.
    """


# %% a contact that cannot be described
@dataclass(frozen=True, kw_only=True)
class NoSurfaceWithFriction(Rejection):
    """
    No collision shape of what a handle names has a friction in a trial.
    """

    handle: str
    """
    The handle of the thing or the arm asked about.
    """


# %% an expectation stated wrongly
@dataclass(frozen=True, kw_only=True)
class ExpectationOfNoAction(Rejection):
    """
    An expectation is stated of an action its trial does not have.
    """

    action_position: int
    """
    The position the expectation names.
    """

    action_count: int
    """
    How many actions the trial has.
    """


# %% a trial the policy does not let run
@dataclass(frozen=True, kw_only=True)
class TrialRestsOnNoCall(Rejection):
    """
    A trial rests on a call that was not made in the conversation before it.
    """

    cited_call: int
    """
    The number of the call the trial says it rests on.
    """

    calls_made: int
    """
    How many calls a trial could rest on were made before it.
    """


@dataclass(frozen=True, kw_only=True)
class TrialsBeyondWorth(Rejection):
    """
    More trials are asked for than the request being resolved is still worth.
    """

    trials_worth: int
    """
    How many trials the request is worth to whoever made it.
    """

    trials_run: int
    """
    How many trials were run for the request already.
    """

    trials_asked: int
    """
    How many trials are asked for now.
    """


@dataclass(frozen=True, kw_only=True)
class TrialOfWhatWasNotMeasured(Rejection):
    """
    A trial tries an individual a tool measures, and rests neither on that measure of it
    nor on an earlier trial of it.
    """

    handle: str
    """
    The handle of the individual tried.
    """

    measuring_tool: str
    """
    The name of the tool that measures individuals of its kind.
    """


# %% an answer that does not judge its trials
@dataclass(frozen=True, kw_only=True)
class TrialsLeftUnjudged(Rejection):
    """
    An answer does not judge every trial run for its question.
    """

    trial_numbers: list[int]
    """
    The numbers of the trials run for the question that the answer does not judge.
    """


@dataclass(frozen=True, kw_only=True)
class JudgedTrialsNotRun(Rejection):
    """
    An answer judges trials that were not run for its question, or one trial twice.
    """

    trial_numbers: list[int]
    """
    The numbers judged that name no trial of the question, or name one again.
    """


# %% a question stated wrongly
@dataclass(frozen=True, kw_only=True)
class FixedBeyondTheRequest(Rejection):
    """
    A question fixes individuals the request being resolved does not fix itself.
    """

    handles: list[str]
    """
    The handles the question fixes that the request neither gives nor names.
    """

    request_fixes: list[str]
    """
    The handles of the individuals the request gives or names in its conditions.
    """
