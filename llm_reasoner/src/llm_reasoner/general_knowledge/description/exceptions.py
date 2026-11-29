"""
The errors of building and reading the description of a kind of action.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% reading a stereotype
@dataclass(kw_only=True)
class TermNotStatedInStereotype(LLMReasonerError):
    """
    A stereotype was asked for the fragment stated for a term it does not state.
    """

    term_iri: str
    """
    The IRI of the term asked about.
    """

    action_class_name: str
    """
    The name of the class of the action the stereotype describes.
    """

    def error_message(self) -> str:
        return (
            f"the stereotype of {self.action_class_name} states nothing for the term "
            f"{self.term_iri}"
        )

    def suggest_correction(self) -> str:
        return (
            "ask for a role, a quantity or a kind of phase the profile of "
            f"{self.action_class_name} declares"
        )


@dataclass(kw_only=True)
class ViewNotStated(LLMReasonerError):
    """
    A stereotype was asked about a view of its action that it does not state yet.
    """

    required_class_name: str
    """
    The name of the generated class the view is rooted in, which the stereotype holds no
    fragment of.
    """

    action_class_name: str
    """
    The name of the class of the action the stereotype describes.
    """

    def error_message(self) -> str:
        return (
            f"the stereotype of {self.action_class_name} holds no "
            f"{self.required_class_name}, so the view rooted in it is not stated"
        )

    def suggest_correction(self) -> str:
        return (
            f"have the slice stating a {self.required_class_name} written into the "
            "stereotype before asking about that view"
        )
