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
class AskingBaseNotKept(LLMReasonerError):
    """
    A view was to be asked for a second time, but the description as it stood before the
    view was first written is not kept, so there is nothing to write it into.
    """

    slice_name: str
    """
    The name of the slice to be written again.
    """

    action_class_name: str
    """
    The name of the class of the action the description is of.
    """

    slice_names_before: list[str]
    """
    The names of the slices the description held before the slice, in order.
    """

    def error_message(self) -> str:
        return (
            f"no description of {self.action_class_name} is kept that holds exactly "
            f"the slices written before {self.slice_name}: "
            + ", ".join(self.slice_names_before)
        )

    def suggest_correction(self) -> str:
        return (
            "have the slices written one after the other through the description "
            "knowledge, which keeps the description before each"
        )


@dataclass(kw_only=True)
class PartWithoutOrigin(LLMReasonerError):
    """
    A kept description holds a fragment that neither the ontologies state of the action
    nor any of its slices records as stated, so it cannot be said where it comes from.
    """

    part_name: str
    """
    The name the description refers to the fragment by.
    """

    action_class_name: str
    """
    The name of the class of the action the description is of.
    """

    def error_message(self) -> str:
        return (
            f"no slice of the description of {self.action_class_name} records that it "
            f"stated {self.part_name}"
        )

    def suggest_correction(self) -> str:
        return (
            "have the description written anew: it was kept before slices recorded "
            "the names of what they state"
        )


@dataclass(kw_only=True)
class ViewNotKnown(LLMReasonerError):
    """
    A view was named that is none of the views a description is written in.
    """

    view_name: str
    """
    The name given.
    """

    view_names: list[str]
    """
    The names of the views a description is written in.
    """

    def error_message(self) -> str:
        return f"no view of a description is named {self.view_name}"

    def suggest_correction(self) -> str:
        return "name one of the views: " + ", ".join(self.view_names)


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
