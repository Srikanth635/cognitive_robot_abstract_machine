"""
The errors of reading what the ontologies state of a kind of action.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% profiles
@dataclass(kw_only=True)
class ActionWithoutProfile(LLMReasonerError):
    """
    An action was asked about that no shipped profile describes.
    """

    action_class_name: str
    """
    The name of the class of the action asked about.
    """

    described_action_class_names: list[str]
    """
    The names of the classes of the actions the shipped profiles describe.
    """

    def error_message(self) -> str:
        return f"no profile describes an action of the class {self.action_class_name}"

    def suggest_correction(self) -> str:
        described = ", ".join(self.described_action_class_names)
        return f"ask about one of the described actions: {described}"


@dataclass(kw_only=True)
class TaskWithoutDescriptionClass(LLMReasonerError):
    """
    Not exactly one generated class describes the actions carrying out a task.
    """

    task_iri: str
    """
    The IRI of the task.
    """

    description_class_names: list[str]
    """
    The names of the generated classes fixing that task; empty when none does.
    """

    def error_message(self) -> str:
        fixing = ", ".join(self.description_class_names) or "no class"
        return (
            f"the task {self.task_iri} is fixed by {fixing}, where exactly one class "
            "has to describe it"
        )

    def suggest_correction(self) -> str:
        return (
            "have one description class of the ontologies restrict the kind of "
            "action it describes to that task, then regenerate the vocabulary"
        )


# %% quantities
@dataclass(kw_only=True)
class QuantityNotOfAction(LLMReasonerError):
    """
    A quantity was asked about that the profile of the action does not declare.
    """

    quantity_name: str
    """
    The name of the quantity asked about.
    """

    action_class_name: str
    """
    The name of the class of the action.
    """

    declared_quantity_names: list[str]
    """
    The names of the quantities the action's profile declares.
    """

    def error_message(self) -> str:
        return (
            f"the profile of {self.action_class_name} declares no quantity named "
            f"{self.quantity_name}"
        )

    def suggest_correction(self) -> str:
        if not self.declared_quantity_names:
            return "ask about an action whose profile declares quantities"
        declared = ", ".join(self.declared_quantity_names)
        return f"name one of the quantities the profile declares: {declared}"


# %% kinds
@dataclass(kw_only=True)
class KindsNotAnswered(LLMReasonerError):
    """
    A tool was asked about an action for the kinds a request names, but was given
    nothing to specialise descriptions with.
    """

    tool_name: str
    """
    The name of the tool asked.
    """

    def error_message(self) -> str:
        return f"{self.tool_name} cannot answer for requested kinds here"

    def suggest_correction(self) -> str:
        return "ask without kinds, for the action in general"


# %% roles
@dataclass(kw_only=True)
class RoleNotOfAction(LLMReasonerError):
    """
    A role was asked about that the description of the action does not hold.
    """

    role_name: str
    """
    The name of the role asked about.
    """

    action_class_name: str
    """
    The name of the class of the action asked about.
    """

    role_names: list[str]
    """
    The names of the roles the description of the action holds.
    """

    def error_message(self) -> str:
        return (
            f"the description of {self.action_class_name} holds no role named "
            f"{self.role_name}"
        )

    def suggest_correction(self) -> str:
        return "ask about one of its roles: " + ", ".join(self.role_names)


# %% phases
@dataclass(kw_only=True)
class PhaseNotOfAction(LLMReasonerError):
    """
    A phase was asked about that the description of the action does not hold.
    """

    phase_name: str
    """
    The name of the phase asked about.
    """

    action_class_name: str
    """
    The name of the class of the action asked about.
    """

    phase_names: list[str]
    """
    The names of the phases the description of the action holds.
    """

    def error_message(self) -> str:
        return (
            f"the description of {self.action_class_name} holds no phase named "
            f"{self.phase_name}"
        )

    def suggest_correction(self) -> str:
        return "ask about one of its phases: " + ", ".join(self.phase_names)
