"""
The model answers the resolver's tests replay, each kept as a JSON file.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

from typing_extensions import Any


# %% scripted answers
class ScriptedAnswer(StrEnum):
    """
    The scripted answers, each named by the file holding it.
    """

    BODY_AND_ANGLE_CHOSEN = "body_and_angle_chosen"
    SECOND_BODY_AND_ANGLE_CHOSEN = "second_body_and_angle_chosen"
    BODY_AND_ANGLE_CHOSEN_WITH_WHY = "body_and_angle_chosen_with_why"
    BODY_AND_SMALL_ANGLE_CHOSEN = "body_and_small_angle_chosen"
    TWO_ANGLES_FOR_THE_BODY = "two_angles_for_the_body"
    DEPTH_AND_SUPPORT_LEFT_EMPTY = "depth_and_support_left_empty"
    SIDE_NAMED = "side_named"
    REQUEST_UNSATISFIABLE = "request_unsatisfiable"
    SOURCE_EQUALLY_FITTING = "source_equally_fitting"
    SOURCE_HAS_NO_FITTING_CANDIDATE = "source_has_no_fitting_candidate"
    ANSWER_NOT_AN_ARRAY = "answer_not_an_array"
    ELEMENT_NOT_AN_OBJECT = "element_not_an_object"
    UNKNOWN_SLOT_ANSWERED = "unknown_slot_answered"
    ANGLE_LEFT_UNANSWERED = "angle_left_unanswered"
    ANGLE_AS_TEXT = "angle_as_text"
    TOKEN_OUT_OF_RANGE = "token_out_of_range"
    KIND_CHOSEN = "kind_chosen"
    AMOUNT_AS_A_WORD = "amount_as_a_word"
    AMOUNT_AS_A_COUNT = "amount_as_a_count"
    GRIP_FORCE_CHOSEN = "grip_force_chosen"

    def data(self) -> Any:
        """
        :return: The answer as the parsed JSON data a client returns.
        """
        answer_file = Path(__file__).parent / "resolver_cases" / f"{self}.json"
        return json.loads(answer_file.read_text())
