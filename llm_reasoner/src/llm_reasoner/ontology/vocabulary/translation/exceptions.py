"""
What translating the ontology modules into the generated vocabulary raises when a module
cannot be translated.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% members of a value partition
@dataclass(kw_only=True)
class MemberWithoutLabel(LLMReasonerError):
    """
    A member of a value partition, named by an IRI outside the modules, has no label to
    name its Python member after.
    """

    member: str
    """
    The IRI of the member.
    """

    partition: str
    """
    The IRI of the value partition the member belongs to.
    """

    def error_message(self) -> str:
        return (
            f"the member {self.member} of {self.partition} is named outside the "
            "modules and has no label"
        )

    def suggest_correction(self) -> str:
        return f"give {self.member} an rdfs:label in the module declaring it"


# %% classes and properties
@dataclass(kw_only=True)
class UnsupportedRestriction(LLMReasonerError):
    """
    The ontology states a property restriction the translation cannot represent.
    """

    node: str
    """
    The RDF node of the restriction.
    """

    def error_message(self) -> str:
        return f"the property restriction {self.node} cannot be translated"

    def suggest_correction(self) -> str:
        return (
            "state the restriction with a filler, a value or a cardinality, which the "
            "translation reads"
        )


@dataclass(kw_only=True)
class ConflictingPythonNames(LLMReasonerError):
    """
    Several ontology terms would be written as Python definitions of the same name.
    """

    conflicts: dict[str, list[str]]
    """
    Every shared name, with the IRIs of the terms sharing it.
    """

    def error_message(self) -> str:
        shared = "; ".join(
            f"{name}: {', '.join(iris)}" for name, iris in self.conflicts.items()
        )
        return f"ontology terms would share Python names: {shared}"

    def suggest_correction(self) -> str:
        return "rename the terms in the ontology so that each name is used once"


@dataclass(kw_only=True)
class MissingPropertyRange(LLMReasonerError):
    """
    A property has no range, so its values would be read as terms of a linked ontology,
    while a restriction shows they are classes of our modules.
    """

    property_iri: str
    """
    The IRI of the property.
    """

    def error_message(self) -> str:
        return (
            f"{self.property_iri} has no rdfs:range although a restriction names a "
            "class of our modules as its filler"
        )

    def suggest_correction(self) -> str:
        return "declare the range of the property in the ontology"


# %% formatting
@dataclass(kw_only=True)
class GeneratedModuleFormattingFailed(LLMReasonerError):
    """
    The formatter could not format a generated module.
    """

    output: str
    """
    What the formatter reported.
    """

    def error_message(self) -> str:
        return f"formatting a generated module failed: {self.output}"

    def suggest_correction(self) -> str:
        return "run the formatter on the rendered module by hand to see what it rejects"
