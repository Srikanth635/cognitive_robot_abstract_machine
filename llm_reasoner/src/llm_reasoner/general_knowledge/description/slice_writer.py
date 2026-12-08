"""
Having a language model write one slice of an action's description: the model is told
the view, the classes it may state and the fragments the description holds already, and
states the view's fragments through one tool.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any
from llm_reasoner.agent import GiveAnswer
from llm_reasoner.clients.conversation import (
    Conversation,
    ToolCallingClient,
    UserMessage,
)
from llm_reasoner.general_knowledge.description.answer_format import (
    AnswerFormat,
    FieldKey,
    FragmentKey,
    TypeKey,
)
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.fragment_decoder import (
    ConceptPrefix,
    FragmentDecoder,
)
from llm_reasoner.general_knowledge.description.fragment_encoder import (
    FragmentEncoder,
)
from llm_reasoner.general_knowledge.description.slice_judge import (
    FragmentCheck,
    SliceJudge,
)
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    Stereotype,
)
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.statement_dialogue import StatementDialogue
from llm_reasoner.ontology.graph import OntologyGraph
from llm_reasoner.ontology.vocabulary.linked import LinkedOntologyTerms
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity
from llm_reasoner.prompt_structure import Prompt, PromptBlock, PromptRule


# %% names
class SliceWriterFile(PathEnumeration):
    """
    The files holding what the writer's model is told.
    """

    ROLE = Path(__file__).parent / "prompts" / "slice_writer_role.md"
    """
    What the model is, what it is given and what a description is.
    """

    STATE_FRAGMENTS = (
        Path(__file__).parent / "tool_definitions" / "state_description_fragments.json"
    )
    """
    The tool the model states fragments by.
    """


class SlicePromptSection(StrEnum):
    """
    The sections of what the writer tells its model.
    """

    ROLE = "role"
    """
    What the model is and what it states.
    """

    RULES = "rules"
    """
    How the model states fragments.
    """

    ACTION = "action"
    """
    The action whose description is being written.
    """

    VIEW = "view"
    """
    The view of the action to state.
    """

    REQUIRED = "required"
    """
    What the description has to hold once the view is stated.
    """

    TYPES = "types"
    """
    The types of fragment the model may state.
    """

    EXTENDABLE = "extendable"
    """
    The fields the model may give fragments the description holds already.
    """

    MEMBERS = "members"
    """
    What the members of the enumerations a field takes mean.
    """

    GIVEN = "given"
    """
    The fragments the description holds already that the model may refer to.
    """


class SliceRuleName(StrEnum):
    """
    The rules the writer's model states fragments by.
    """

    STATEMENT = "statement"
    """
    How the fragments are given.
    """

    FRAGMENTS = "fragments"
    """
    What a fragment is made of.
    """

    REFERENCES = "references"
    """
    How one fragment refers to another.
    """

    TYPES_AND_FIELDS = "types_and_fields"
    """
    Which types and fields may be used.
    """

    GIVEN = "given"
    """
    How the fragments the description holds already are used.
    """

    EXTENSIONS = "extensions"
    """
    How a fragment the description holds already is given further fields.
    """

    CONCEPTS = "concepts"
    """
    How a concept is written.
    """

    STEREOTYPE = "stereotype"
    """
    That what is stated holds of every scene.
    """

    LABELS = "labels"
    """
    How a fragment says in words what it stands for.
    """

    REPAIR = "repair"
    """
    What to do with a refusal.
    """


class DescribedSliceKey(StrEnum):
    """
    The keys of what the model is told of the action and of what the view requires.
    """

    NAME = "name"
    """
    The name of the action.
    """

    TASK = "task"
    """
    The task the action carries out.
    """

    DEFINITION = "definition"
    """
    What the ontologies say the task means.
    """

    DESCRIPTION_FIELD = "description_field"
    """
    A field of the description the view fills.
    """

    NEEDS = "needs"
    """
    The types the field needs a fragment of each of.
    """


# %% what a writing is about
@dataclass(frozen=True, kw_only=True)
class DescribedSubject:
    """
    What a writer's model is told of what it describes.
    """

    role: str
    """
    What the model is, what it is given and what a description is.
    """

    told: PromptBlock
    """
    The section telling the model whose description is being written.
    """


# %% what a writing gives
@dataclass(frozen=True, kw_only=True)
class WrittenSlice:
    """
    One slice of a description as a model wrote it, with where it comes from.
    """

    slice_name: StrEnum
    """
    The slice written.
    """

    fragments: list[DescriptionEntity]
    """
    The fragments the model stated, which the stereotype now holds.
    """

    client_identity: str
    """
    The model that stated them.
    """

    repairs: int
    """
    How many refused statements were sent back before this one was accepted.
    """


# %% the writer
@dataclass(kw_only=True)
class SliceWriter:
    """
    Has a language model write one slice of the description of an action.

    .. note:: What the model states is its own knowledge and stays a hypothesis; only
        whether it fits the ontologies' rules is checked here.
    """

    profiles: ActionProfiles
    """
    The profiles of the described actions.
    """

    client: ToolCallingClient
    """
    The model asked.
    """

    suite: StereotypeSuite
    """
    The rules a stereotype extended by a slice has to pass.
    """

    linked_terms: LinkedOntologyTerms = field(default_factory=LinkedOntologyTerms)
    """
    The classes the linked ontologies declare, which a concept named in their
    namespaces must be among.
    """

    max_repairs: int = 2
    """
    How often a refused statement is sent back before the writer gives up.
    """

    def write(
        self, *, stereotype: ActionStereotype, description_slice: DescriptionSlice
    ) -> WrittenSlice:
        """
        :param stereotype: The stereotype of an action, which the slice is added to.
        :param description_slice: The slice to write.
        :return: The slice as the model wrote it; the stereotype now holds its
            fragments.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed, in which case the stereotype is as it was.
        """
        profile = self.profiles.profile_of(
            action_class_name=stereotype.action_class_name
        )
        return self.write_about(
            stereotype=stereotype,
            description_slice=description_slice,
            subject=DescribedSubject(
                role=SliceWriterFile.ROLE.read_text().strip(),
                told=PromptBlock(
                    section=SlicePromptSection.ACTION,
                    body=json.dumps(
                        {
                            DescribedSliceKey.NAME: profile.action_class.local_name,
                            DescribedSliceKey.TASK: profile.task.local_name,
                            DescribedSliceKey.DEFINITION: profile.task.definition,
                        }
                    ),
                ),
            ),
        )

    def write_about(
        self,
        *,
        stereotype: Stereotype,
        description_slice: DescriptionSlice,
        subject: DescribedSubject,
        further_checks: Sequence[FragmentCheck] = (),
    ) -> WrittenSlice:
        """
        :param stereotype: A stereotype, which the slice is added to.
        :param description_slice: The slice to write.
        :param subject: What the model is told of what the stereotype describes.
        :param further_checks: What the stated fragments have to pass beyond the
            ontologies' rules.
        :return: The slice as the model wrote it; the stereotype now holds its
            fragments.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed, in which case the stereotype is as it was.
        """
        answer_format = self.answer_format(
            stereotype=stereotype, description_slice=description_slice
        )
        judge = SliceJudge(
            stereotype=stereotype,
            description_slice=description_slice,
            decoder=FragmentDecoder(
                answer_format=answer_format,
                given=stereotype.fragments_by_identifier(),
                linked_terms=self.linked_terms,
            ),
            suite=self.suite,
            further_checks=further_checks,
        )
        conversation = Conversation(
            system_prompt=self._prompt_of_role(role=subject.role).render()
        )
        conversation.messages.append(
            UserMessage(
                text=self.request(
                    subject=subject,
                    stereotype=stereotype,
                    description_slice=description_slice,
                    answer_format=answer_format,
                ).render()
            )
        )
        accepted = StatementDialogue(
            client=self.client,
            statement_tool=GiveAnswer(definition_file=SliceWriterFile.STATE_FRAGMENTS),
            max_repairs=self.max_repairs,
        ).accepted_statement(conversation=conversation, judge=judge.judge)
        return WrittenSlice(
            slice_name=description_slice.name,
            fragments=accepted.value.fragments,
            client_identity=self.client.identity,
            repairs=accepted.repairs,
        )

    def answer_format(
        self, *, stereotype: Stereotype, description_slice: DescriptionSlice
    ) -> AnswerFormat:
        """
        :return: The format a statement of the slice is given in: the slice's classes,
            which may refer to the classes the stereotype holds fragments of, and the
            members the action's ontology and those it imports declare.
        """
        return AnswerFormat(
            vocabulary=self.profiles.queries.vocabulary,
            stated_classes=description_slice.stated_classes,
            given_classes=tuple(
                dict.fromkeys(type(fragment) for fragment in stereotype.fragments)
            ),
            extended_fields=description_slice.extended_fields,
            left_out_fields=description_slice.left_out_fields,
            member_ontology_iris=tuple(
                OntologyGraph.from_ontology(
                    registry=self.profiles.registry,
                    ontology_iri=stereotype.ontology_iri,
                ).ontology_iris
            ),
        )

    # %% what the model is told
    def system_prompt(self) -> Prompt:
        """
        :return: The writer's system prompt for an action: the model's role and the
            rules it states fragments by.
        """
        return self._prompt_of_role(role=SliceWriterFile.ROLE.read_text().strip())

    def _prompt_of_role(self, *, role: str) -> Prompt:
        """
        :param role: What the model is, what it is given and what a description is.
        :return: The system prompt of a model with that role: the role and the rules
            it states fragments by.
        """
        return Prompt(
            blocks=[
                PromptBlock(section=SlicePromptSection.ROLE, body=role),
                PromptBlock(
                    section=SlicePromptSection.RULES,
                    body="\n".join(rule.render() for rule in self.rules()),
                ),
            ]
        )

    @staticmethod
    def rules() -> list[PromptRule]:
        """
        :return: The rules the model states fragments by, in the order they are
            stated.
        """
        tool = GiveAnswer(
            definition_file=SliceWriterFile.STATE_FRAGMENTS
        ).definition.name
        return [
            PromptRule(
                name=SliceRuleName.STATEMENT,
                text=f"state the fragments by calling {tool} once; never answer in "
                "plain text.",
            ),
            PromptRule(
                name=SliceRuleName.FRAGMENTS,
                text=f'every fragment has an "{FragmentKey.IDENTIFIER}", a '
                f'"{FragmentKey.TYPE}" and the fields of that type you give a value; '
                "leave out a field you cannot fill, and never write null.",
            ),
            PromptRule(
                name=SliceRuleName.REFERENCES,
                text=f'an "{FragmentKey.IDENTIFIER}" is a short name unique among '
                "your fragments; a field taking a fragment takes such a name, or, "
                "for a fragment nothing else refers to, the fragment itself written "
                f'in place with its "{FragmentKey.TYPE}" and fields and without an '
                f'"{FragmentKey.IDENTIFIER}"; every fragment you state is referred '
                f"to by another or is of a type <{SlicePromptSection.REQUIRED}> "
                "names.",
            ),
            PromptRule(
                name=SliceRuleName.TYPES_AND_FIELDS,
                text=f"use only the types and fields <{SlicePromptSection.TYPES}> "
                f'lists; a field whose "{FieldKey.MANY}" is true takes a list, a '
                "field taking an enumeration takes one of the names listed for it, "
                f"which <{SlicePromptSection.MEMBERS}> explains, and what a type "
                f'"{TypeKey.REQUIRES}" has to be stated.',
            ),
            PromptRule(
                name=SliceRuleName.GIVEN,
                text=f"refer to a fragment of <{SlicePromptSection.GIVEN}> by its "
                f'"{FragmentKey.IDENTIFIER}" wherever it is what you mean; never '
                "state it again, and state a fragment of your own only for what "
                "none of them stands for.",
            ),
            PromptRule(
                name=SliceRuleName.EXTENSIONS,
                text="to give a given fragment a field "
                f"<{SlicePromptSection.EXTENDABLE}> lists for its type, state an "
                f'entry with that fragment\'s "{FragmentKey.IDENTIFIER}" and '
                f'"{FragmentKey.TYPE}" and only those fields; a field it states '
                "already may not be stated anew.",
            ),
            PromptRule(
                name=SliceRuleName.CONCEPTS,
                text="a field taking a concept takes the IRI of a class a linked "
                f"ontology declares, or {ConceptPrefix.HYPOTHESIS}:<Name> for a "
                "concept they lack; never invent a term of a linked ontology.",
            ),
            PromptRule(
                name=SliceRuleName.STEREOTYPE,
                text="state what holds of the action in every scene: no thing of one "
                "scene, no measured value, and no number you would have to guess.",
            ),
            PromptRule(
                name=SliceRuleName.LABELS,
                text=f'give every fragment a "{FragmentKey.LABEL}" saying in a few '
                "plain words what it stands for.",
            ),
            PromptRule(
                name=SliceRuleName.REPAIR,
                text="a refused statement lists what was wrong with it; correct that "
                "and state all the fragments again.",
            ),
        ]

    def request(
        self,
        *,
        subject: DescribedSubject,
        stereotype: Stereotype,
        description_slice: DescriptionSlice,
        answer_format: AnswerFormat,
    ) -> Prompt:
        """
        :return: What the model is asked: what is described, the view, what the
            description has to hold afterwards, the types it may state and the
            fragments it may refer to.
        """
        vocabulary = answer_format.vocabulary
        required = [
            {
                DescribedSliceKey.DESCRIPTION_FIELD: part.description_field,
                DescribedSliceKey.NEEDS: [
                    vocabulary.written_name(python_type=needed)
                    for needed in part.required_classes
                ],
            }
            for part in description_slice.parts
        ]
        referable = tuple(answer_format.referable_given_classes())
        encoder = FragmentEncoder(
            vocabulary=vocabulary, identifiers=stereotype.identifiers
        )
        given = [
            encoder.entry(fragment=fragment)
            for fragment in stereotype.fragments
            if isinstance(fragment, referable)
        ]
        return Prompt(
            blocks=[
                subject.told,
                PromptBlock(
                    section=SlicePromptSection.VIEW, body=description_slice.brief
                ),
                PromptBlock(
                    section=SlicePromptSection.REQUIRED, body=json.dumps(required)
                ),
                PromptBlock(
                    section=SlicePromptSection.TYPES,
                    body=self._one_to_a_line(entries=answer_format.described_types()),
                ),
                PromptBlock(
                    section=SlicePromptSection.EXTENDABLE,
                    body=self._one_to_a_line(
                        entries=answer_format.described_extensions()
                    ),
                ),
                PromptBlock(
                    section=SlicePromptSection.MEMBERS,
                    body="\n".join(
                        f"{enumeration}:\n" + self._one_to_a_line(entries=members)
                        for enumeration, members in (
                            answer_format.described_members().items()
                        )
                    ),
                ),
                PromptBlock(
                    section=SlicePromptSection.GIVEN,
                    body=self._one_to_a_line(entries=given),
                ),
            ]
        )

    @staticmethod
    def _one_to_a_line(*, entries: list[dict[str, Any]]) -> str:
        """
        :param entries: Entries of a section.
        :return: The entries as a JSON list, one entry to a line.
        """
        return "[\n" + ",\n".join(json.dumps(entry) for entry in entries) + "\n]"
