"""
The errors of checking a description against the rules the ontologies state.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError
from llm_reasoner.ontology.vocabulary.terms import ClassExpression


# %% class expressions
@dataclass(kw_only=True)
class UnsupportedClassExpression(LLMReasonerError):
    """
    A class expression of a kind the closed-world reading does not cover.
    """

    expression: ClassExpression
    """
    The class expression.
    """

    def error_message(self) -> str:
        return f"cannot decide who belongs to the class expression {self.expression}"

    def suggest_correction(self) -> str:
        return (
            "state the rule with named classes, enumerations, intersections, unions, "
            "complements and property restrictions, or teach the closed-world reading "
            "the new kind of expression"
        )
