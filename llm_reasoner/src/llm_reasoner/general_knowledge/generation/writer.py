"""
Having a language model state the dependencies between the quantities of a kind of
action: the model is told the quantities, states what follows from what through one
tool, and is sent back whatever does not hold together.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration

from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import (
    Conversation,
    ToolCallingClient,
    UserMessage,
)
from llm_reasoner.general_knowledge.generation.dependencies import (
    DependencyJudge,
    StatedDependencyKey,
)
from llm_reasoner.general_knowledge.generation.store import (
    GeneratedDependencies,
    HypothesisRecord,
)
from llm_reasoner.general_knowledge.profiles import ActionProfile, ActionProfiles
from llm_reasoner.general_knowledge.statement_dialogue import StatementDialogue
from llm_reasoner.ontology.vocabulary.generated.core.action_description_core import (
    ParameterDefinition,
)
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule


# %% names
class DependencyWriterFile(PathEnumeration):
    """
    The files holding what the writer's model is told.
    """

    ROLE = Path(__file__).parent / "prompts" / "dependency_writer_role.md"
    """
    What the model is, what it is given and what a dependency is.
    """

    STATE_DEPENDENCIES = (
        Path(__file__).parent / "tool_definitions" / "state_quantity_dependencies.json"
    )
    """
    The tool the model states the dependencies by.
    """


class DependencyPromptSection(StrEnum):
    """
    The sections of what the writer tells its model.
    """

    ROLE = "role"
    """
    What the model is and what it states.
    """

    RULES = "rules"
    """
    How the model states dependencies.
    """

    ACTION = "action"
    """
    The action whose quantities are asked about.
    """

    QUANTITIES = "quantities"
    """
    The quantities asked about.
    """


class DependencyRuleName(StrEnum):
    """
    The rules the writer's model states dependencies by.
    """

    STATEMENT = "statement"
    """
    How the dependencies are given.
    """

    EVERY_QUANTITY = "every_quantity"
    """
    That every quantity is accounted for.
    """

    DIRECT = "direct"
    """
    Which dependencies are stated.
    """

    NAMES = "names"
    """
    How a quantity is named.
    """

    NO_CIRCLE = "no_circle"
    """
    That dependencies never lead back to where they started.
    """

    REPAIR = "repair"
    """
    What to do with a refusal.
    """


class DescribedActionKey(StrEnum):
    """
    The keys of what the model is told of the action and of each of its quantities.
    """

    NAME = "name"
    """
    The name of the action or of the quantity.
    """

    TASK = "task"
    """
    The task the action carries out.
    """

    DEFINITION = "definition"
    """
    What the ontologies say the task or the quantity means.
    """

    UNIT = "unit"
    """
    The IRI of the unit a quantity's value is given in.
    """

    REQUIRED_ORIGIN = "required_origin"
    """
    Where a quantity's value has to come from.
    """


# %% the writer
@dataclass(kw_only=True)
class DependencyWriter:
    """
    Has a language model state which quantities of an action follow from which others.

    .. note:: What the model states is its own knowledge and stays a hypothesis; only
        whether it holds together is checked here.
    """

    profiles: ActionProfiles
    """
    The profiles naming the quantities of each action.
    """

    client: ToolCallingClient
    """
    The model asked.
    """

    max_repairs: int = 2
    """
    How often a refused statement is sent back before the writer gives up.
    """

    def write(self, *, action_class_name: str) -> GeneratedDependencies:
        """
        :param action_class_name: The name of the class of an executed action.
        :return: The dependencies between the action's quantities as the model stated
            them, with where they come from.
        :raises ActionWithoutProfile: When no shipped profile describes the action.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed.
        """
        profile = self.profiles.profile_of(action_class_name=action_class_name)
        judge = DependencyJudge(
            ontology_iri=profile.ontology_iri,
            quantities=[
                ParameterDefinition(quantity.iri) for quantity in profile.quantities
            ],
        )
        conversation = Conversation(system_prompt=self.system_prompt().render())
        conversation.messages.append(
            UserMessage(text=self.request(profile=profile).render())
        )
        accepted = StatementDialogue(
            client=self.client,
            statement_tool=GiveAnswer(
                definition_file=DependencyWriterFile.STATE_DEPENDENCIES
            ),
            max_repairs=self.max_repairs,
        ).accepted_statement(conversation=conversation, judge=judge.judge)
        return GeneratedDependencies(
            record=HypothesisRecord(
                action_class_name=action_class_name,
                ontology_iri=profile.ontology_iri,
                ontology_version=profile.version,
                client_identity=self.client.identity,
                repairs=accepted.repairs,
            ),
            dependencies=accepted.value,
        )

    # %% what the model is told
    def system_prompt(self) -> Prompt:
        """
        :return: The writer's system prompt: the model's role and the rules it states
            dependencies by.
        """
        return Prompt(
            blocks=[
                PromptBlock(
                    section=DependencyPromptSection.ROLE,
                    body=DependencyWriterFile.ROLE.read_text().strip(),
                ),
                PromptBlock(
                    section=DependencyPromptSection.RULES,
                    body="\n".join(rule.render() for rule in self.rules()),
                ),
            ]
        )

    @staticmethod
    def rules() -> list[PromptRule]:
        """
        :return: The rules the model states dependencies by, in the order they are
            stated.
        """
        tool = GiveAnswer(
            definition_file=DependencyWriterFile.STATE_DEPENDENCIES
        ).definition.name
        return [
            PromptRule(
                name=DependencyRuleName.STATEMENT,
                text=f"state the dependencies by calling {tool} once; never answer in "
                "plain text.",
            ),
            PromptRule(
                name=DependencyRuleName.EVERY_QUANTITY,
                text="give one entry for every quantity you were given, with an empty "
                f'"{StatedDependencyKey.DEPENDS_ON}" for a quantity that follows from '
                "none of the others, such as one that is measured, read from the "
                "request or a property of a material.",
            ),
            PromptRule(
                name=DependencyRuleName.DIRECT,
                text="state only what a quantity follows from directly; when it "
                "follows from a second quantity only through a first, state the first "
                "alone.",
            ),
            PromptRule(
                name=DependencyRuleName.NAMES,
                text="name a quantity exactly as you were given it, and name no other.",
            ),
            PromptRule(
                name=DependencyRuleName.NO_CIRCLE,
                text="no quantity follows from itself, and no chain of dependencies "
                "leads back to the quantity it started from.",
            ),
            PromptRule(
                name=DependencyRuleName.REPAIR,
                text="a refused statement lists what was wrong with it; correct that "
                "and state all the dependencies again.",
            ),
        ]

    @staticmethod
    def request(*, profile: ActionProfile) -> Prompt:
        """
        :param profile: The profile of the action asked about.
        :return: What the model is asked: the action with its task, and every quantity
            of the action with what the ontologies state of it.
        """
        action = {
            DescribedActionKey.NAME: profile.action_class.local_name,
            DescribedActionKey.TASK: profile.task.local_name,
            DescribedActionKey.DEFINITION: profile.task.definition,
        }
        quantities = [
            {
                DescribedActionKey.NAME: quantity.local_name,
                DescribedActionKey.DEFINITION: quantity.definition,
                DescribedActionKey.UNIT: quantity.canonical_unit_iri,
                DescribedActionKey.REQUIRED_ORIGIN: quantity.required_origin.local_name,
            }
            for quantity in profile.quantities
        ]
        return Prompt(
            blocks=[
                PromptBlock(
                    section=DependencyPromptSection.ACTION, body=json.dumps(action)
                ),
                PromptBlock(
                    section=DependencyPromptSection.QUANTITIES,
                    body=json.dumps(quantities, indent=1),
                ),
            ]
        )
