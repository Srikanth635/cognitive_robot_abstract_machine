"""
Judging what a language model states for one slice of a description: the fragments are
read, made part of the stereotype, and kept only when the description then holds what
the slice requires and breaks no rule.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from operator import attrgetter

from typing_extensions import Any

from llm_reasoner.general_knowledge.description.answer_format import FieldKind
from llm_reasoner.general_knowledge.description.assessment import (
    StereotypeAssessment,
    StereotypeSuite,
)
from llm_reasoner.general_knowledge.description.fragment_decoder import (
    FragmentDecoder,
    FragmentsRefused,
    StatedFragments,
)
from llm_reasoner.general_knowledge.description.slices import (
    DescriptionSlice,
    SlicePart,
)
from llm_reasoner.general_knowledge.description.stereotype import Stereotype
from llm_reasoner.ontology.acceptance.rules import Violation
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity, PropertyTerm


# %% checks beyond the ontologies' rules
@dataclass(kw_only=True)
class FragmentCheck(ABC):
    """
    A check of stated fragments beyond the ontologies' rules, such as against what a
    world holds, made before the fragments become part of a stereotype.
    """

    @abstractmethod
    def problems(self, *, decoded: StatedFragments) -> list[str]:
        """
        :param decoded: The fragments a statement holds, as they were read.
        :return: Everything wrong with them, each naming the fragment at fault; empty
            when they pass.
        """


# %% the judge
@dataclass(kw_only=True)
class SliceJudge:
    """
    Reads what a model states for one slice of one stereotype and decides whether the
    stereotype keeps it.
    """

    stereotype: Stereotype
    """
    The stereotype the slice is written for, which an accepted statement extends.
    """

    description_slice: DescriptionSlice
    """
    The slice being written.
    """

    decoder: FragmentDecoder
    """
    Reads a statement into fragments.
    """

    suite: StereotypeSuite
    """
    The rules the extended stereotype has to pass.
    """

    further_checks: Sequence[FragmentCheck] = ()
    """
    What the stated fragments have to pass beyond the ontologies' rules.
    """

    def judge(self, *, stated: Mapping[str, Any]) -> StatedFragments | FragmentsRefused:
        """
        :param stated: A statement of fragments, of the shape its tool gives it.
        :return: The fragments stated, now part of the stereotype, or everything
            wrong with the statement, in which case the stereotype is as it was. A
            fault the stereotype had before is not held against the statement.
        """
        decoded = self.decoder.decode(stated=stated)
        if isinstance(decoded, FragmentsRefused):
            return decoded
        problems = [
            *self._missing_classes(decoded=decoded),
            *self._surplus_fragments(decoded=decoded),
            *self._unreferred_fragments(decoded=decoded),
            *(
                problem
                for check in self.further_checks
                for problem in check.problems(decoded=decoded)
            ),
        ]
        if problems:
            return FragmentsRefused(problems=problems)
        held_before = self._held_before(decoded=decoded)
        self._attach(decoded=decoded)
        extended = replace(
            self.stereotype,
            fragments=[*self.stereotype.fragments, *decoded.fragments],
            identifiers={**self.stereotype.identifiers, **decoded.identifiers},
        )
        assessment = self.suite.assess(stereotype=extended)
        problems = self._rule_problems(
            assessment=assessment,
            faults_before=(
                self._faults_without(decoded=decoded, held_before=held_before)
                if assessment.faults
                else []
            ),
            decoded=decoded,
            extended=extended,
        )
        if problems:
            self._restore(held_before=held_before)
            return FragmentsRefused(problems=problems)
        self.stereotype.add_fragments(
            fragments=decoded.fragments, identifiers=decoded.identifiers
        )
        return decoded

    # %% what the slice requires
    def _missing_classes(self, *, decoded: StatedFragments) -> list[str]:
        """
        :return: For every class the slice requires in a field of the description
            that no stated fragment is of, that it is missing; nothing for a slice
            that may state nothing.
        """
        if self.description_slice.may_state_nothing:
            return []
        vocabulary = self.decoder.answer_format.vocabulary
        return [
            f"the description's {part.description_field} needs a fragment of type "
            f"{vocabulary.written_name(python_type=required)}, and you stated none"
            for part in self.description_slice.parts
            for required in part.required_classes
            if not any(isinstance(stated, required) for stated in decoded.fragments)
        ]

    def _surplus_fragments(self, *, decoded: StatedFragments) -> list[str]:
        """
        :return: For every field of the description holding one value that more than
            one stated fragment would go into, that it takes one.
        """
        description = self.stereotype.description
        vocabulary = self.decoder.answer_format.vocabulary
        problems = []
        for part in self.description_slice.parts:
            stated = self._fragments_of_part(part=part, decoded=decoded)
            term = PropertyTerm.of_field(
                clazz=type(description), field_name=part.description_field
            )
            if term.functional and len(stated) > 1:
                needed = ", ".join(
                    vocabulary.written_name(python_type=required)
                    for required in part.required_classes
                )
                problems.append(
                    f"the description's {part.description_field} takes one fragment "
                    f"of type {needed}, and you stated {len(stated)}: "
                    + ", ".join(decoded.identifiers[id(one)] for one in stated)
                )
        return problems

    def _unreferred_fragments(self, *, decoded: StatedFragments) -> list[str]:
        """
        :return: For every stated fragment that neither goes into a field of the
            description nor is referred to by another stated fragment, that it hangs
            loose.
        """
        referred = {
            id(fragment)
            for part in self.description_slice.parts
            for fragment in self._fragments_of_part(part=part, decoded=decoded)
        }
        held_values = [
            *(extension.value for extension in decoded.extensions),
            *(
                attrgetter(stated_field.name)(fragment)
                for fragment in decoded.fragments
                for stated_field in self.decoder.answer_format.type_of(
                    fragment=fragment
                ).fields
                if stated_field.kind is FieldKind.FRAGMENT
            ),
        ]
        for held in held_values:
            values = held if isinstance(held, list) else [held]
            referred.update(id(value) for value in values if value is not None)
        return [
            f"fragment '{decoded.identifiers[id(fragment)]}' is referred to by no "
            "other fragment and is not one the view puts into the description; "
            "refer to it or leave it out"
            for fragment in decoded.fragments
            if id(fragment) not in referred
        ]

    @staticmethod
    def _fragments_of_part(
        *, part: SlicePart, decoded: StatedFragments
    ) -> list[DescriptionEntity]:
        """
        :return: The stated fragments that go into the part's field of the
            description: those of a class the part requires.
        """
        return [
            fragment
            for fragment in decoded.fragments
            if isinstance(fragment, part.required_classes)
        ]

    # %% making the fragments part of the description
    def _held_before(
        self, *, decoded: StatedFragments
    ) -> list[tuple[DescriptionEntity, str, Any]]:
        """
        :return: What every field the statement is about to change holds now: each
            field of the description the slice fills and each field of a given
            fragment the statement extends, with the fragment and the field's name.
        """
        description = self.stereotype.description
        return [
            *(
                (
                    description,
                    part.description_field,
                    attrgetter(part.description_field)(description),
                )
                for part in self.description_slice.parts
            ),
            *(
                (
                    extension.fragment,
                    extension.field_name,
                    attrgetter(extension.field_name)(extension.fragment),
                )
                for extension in decoded.extensions
            ),
        ]

    @staticmethod
    def _restore(*, held_before: list[tuple[DescriptionEntity, str, Any]]) -> None:
        """
        Gives every field a statement changed what it held before.

        :param held_before: The fields with what they held, as :meth:`_held_before`
            gives them.
        """
        for holder, name, held in held_before:
            setattr(holder, name, held)

    def _faults_without(
        self,
        *,
        decoded: StatedFragments,
        held_before: list[tuple[DescriptionEntity, str, Any]],
    ) -> list[Violation]:
        """
        :return: The faults the stereotype has without the statement, found by taking
            the attached statement out, assessing, and attaching it again.
        """
        self._restore(held_before=held_before)
        faults = self.suite.assess(stereotype=self.stereotype).faults
        self._attach(decoded=decoded)
        return faults

    def _attach(self, *, decoded: StatedFragments) -> None:
        """
        Puts the stated fragments of the classes each part requires into the part's
        field of the description: beside what a field holding several values holds, in
        place of what a field holding one value holds. Then gives the given fragments
        what the statement states of them.
        """
        description = self.stereotype.description
        for part in self.description_slice.parts:
            stated = self._fragments_of_part(part=part, decoded=decoded)
            if not stated:
                continue
            term = PropertyTerm.of_field(
                clazz=type(description), field_name=part.description_field
            )
            if term.functional:
                setattr(description, part.description_field, stated[-1])
                continue
            held = attrgetter(part.description_field)(description)
            setattr(description, part.description_field, [*held, *stated])
        for extension in decoded.extensions:
            setattr(extension.fragment, extension.field_name, extension.value)

    # %% what the rules say of the extended stereotype
    def _rule_problems(
        self,
        *,
        assessment: StereotypeAssessment,
        faults_before: list[Violation],
        decoded: StatedFragments,
        extended: Stereotype,
    ) -> list[str]:
        """
        :param assessment: What the rules found of the extended stereotype.
        :param faults_before: The faults the stereotype had before it was extended.
        :return: Every fault the statement brings, and every part a stated fragment
            still leaves open, as the model is told them.
        """
        stated = {id(fragment) for fragment in decoded.fragments}
        return [
            *(
                self._described(violation=fault, extended=extended)
                for fault in assessment.faults
                if fault not in faults_before
            ),
            *(
                f"fragment '{extended.identifier(fragment=part.fragment)}' is "
                f"incomplete: {part.requirement}"
                for part in assessment.open_parts
                if id(part.fragment) in stated
            ),
        ]

    def _described(self, *, violation: Violation, extended: Stereotype) -> str:
        """
        :return: A fault as the model is told it, naming the fragment at fault and the
            fragments it concerns by their names where they have one.
        """
        vocabulary = self.decoder.answer_format.vocabulary
        named = [
            f"{vocabulary.written_name(python_type=type(fragment))} "
            f"'{extended.identifiers.get(id(fragment), fragment)}'"
            for fragment in (violation.fragment, *violation.involved)
        ]
        described = f"[{violation.rule}] {named[0]}: {violation.reason}"
        if not violation.involved:
            return described
        return described + "; concerns " + ", ".join(named[1:])
