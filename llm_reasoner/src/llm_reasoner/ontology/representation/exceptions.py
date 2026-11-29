"""
What reading a hypothesis from RDF refuses.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% individuals
@dataclass(kw_only=True)
class AmbiguousIndividualType(LLMReasonerError):
    """
    An individual belongs to several vocabulary classes, none of which specialises all
    the others, so no single generated class can stand for it.
    """

    individual: str
    """
    The IRI of the individual.
    """

    classes: list[str]
    """
    The names of the competing classes.
    """

    def error_message(self) -> str:
        return (
            f"{self.individual} belongs to {', '.join(self.classes)}, of which none "
            "specialises the others"
        )

    def suggest_correction(self) -> str:
        return "type the individual with one class, or with classes one of which specialises the rest"


@dataclass(kw_only=True)
class SeveralValuesOfFunctionalProperty(LLMReasonerError):
    """
    An individual states several values of a property that takes at most one.
    """

    individual: str
    """
    The IRI of the individual.
    """

    property_iri: str
    """
    The IRI of the property.
    """

    def error_message(self) -> str:
        return (
            f"{self.individual} states several values of {self.property_iri}, which "
            "takes at most one"
        )

    def suggest_correction(self) -> str:
        return "state one value of the property for the individual"


# %% concepts
@dataclass(kw_only=True)
class ConceptWrittenAsIndividual(LLMReasonerError):
    """
    A fragment's concept is written as the IRI of a term rather than as an instance of
    the term's class.
    """

    individual: str
    """
    The IRI of the fragment.
    """

    property_iri: str
    """
    The IRI of the concept's property.
    """

    term: str
    """
    The IRI written as the value.
    """

    def error_message(self) -> str:
        return (
            f"{self.individual} has {self.term} as its value of {self.property_iri}, "
            "which takes an instance of a class"
        )

    def suggest_correction(self) -> str:
        return "write the concept as an anonymous instance of its class"


@dataclass(kw_only=True)
class AmbiguousConceptType(LLMReasonerError):
    """
    A fragment's concept is an instance of several classes, or of none, so no single
    class names it.
    """

    individual: str
    """
    The IRI of the fragment.
    """

    property_iri: str
    """
    The IRI of the concept's property.
    """

    classes: list[str]
    """
    The IRIs of the classes the concept is an instance of.
    """

    def error_message(self) -> str:
        named = ", ".join(self.classes) if self.classes else "no class"
        return (
            f"the value of {self.property_iri} of {self.individual} is an instance of "
            f"{named}, not of exactly one class"
        )

    def suggest_correction(self) -> str:
        return "type the concept's anonymous instance with the one class it names"
