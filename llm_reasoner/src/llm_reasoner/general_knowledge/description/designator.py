"""
The comprehensive designator of an action: its whole description as one object, for the
action in general or for the kinds a request names, in which every part says which view
it belongs to, who stated it and how it is backed, and which says of itself what is not
settled yet.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from krrood.entity_query_language.factories import an, entity, variable

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.general_knowledge.description.assessment import OpenPart
from llm_reasoner.general_knowledge.description.designator_fields import (
    DesignatorField,
    DesignatorFields,
)
from llm_reasoner.general_knowledge.description.exceptions import PartWithoutOrigin
from llm_reasoner.general_knowledge.description.kinds_askings import KindsAskings
from llm_reasoner.general_knowledge.description.narrowed_reading import (
    NarrowedReading,
)
from llm_reasoner.general_knowledge.description.requested_kinds import RequestedKinds
from llm_reasoner.general_knowledge.description.specialisation import Specialisations
from llm_reasoner.general_knowledge.description.specialisation_views import (
    SpecialisationSuffix,
    SpecialisationViews,
)
from llm_reasoner.general_knowledge.description.stereotype import (
    ActionStereotype,
    ActionStereotypes,
)
from llm_reasoner.general_knowledge.description.store import (
    KeptDescription,
    SliceRecord,
)
from llm_reasoner.general_knowledge.description.view_agreement import (
    ViewAgreement,
    ViewDisagreement,
)
from llm_reasoner.general_knowledge.description.view_askings import (
    AskingComparison,
    ViewAskings,
)
from llm_reasoner.ontology.acceptance.rules import Violation
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity, FieldLinkKind


# %% one part and where it comes from
@dataclass(frozen=True, kw_only=True)
class DesignatorPart:
    """
    One fragment of a designator with where it comes from.
    """

    fragment: DescriptionEntity
    """
    The fragment of the description.
    """

    part_name: str
    """
    The name the description refers to the fragment by.
    """

    view_name: str | None
    """
    The name of the view the fragment was stated in; ``None`` for a fragment the
    ontologies state of the action.
    """

    stated_by: str | None
    """
    The model that stated the fragment; ``None`` for a fragment the ontologies state.
    """

    added_by_kinds: bool
    """
    Whether the fragment holds only for the kinds the request names.
    """

    grade: EvidenceGrade
    """
    How the fragment is backed.
    """

    stated_twice: bool | None = None
    """
    Whether a second asking of the fragment's view states what the fragment states;
    ``None`` where no second asking is kept, for a part of a condition, which is not
    compared on its own, and for a fragment the ontologies state.
    """


# %% the designator
@dataclass(kw_only=True)
class ComprehensiveDesignator:
    """
    The description of an action as one object: every view of it, read for the action in
    general or, where a request names kinds, for the narrower action.
    """

    requested_kinds: RequestedKinds | None
    """
    The kinds the request names; ``None`` for the action in general.
    """

    kept: KeptDescription
    """
    The description as it reads for the action, with where it comes from.

    The queries of every view are asked of its stereotype.
    """

    parts: list[DesignatorPart]
    """
    Every fragment of the description that holds for the action, with its origin.
    """

    fields: list[DesignatorField] = field(default_factory=list)
    """
    The fields of the executed action the profile ties to a role or a quantity, each
    with what the request names for it and what the description says bearing on it.
    """

    field_names_left_out: list[str] = field(default_factory=list)
    """
    The names of the fields of the executed action the description says nothing of,
    as the profile declares them.
    """

    open_parts: list[OpenPart] = field(default_factory=list)
    """
    What the ontologies require of the description that it does not state yet.
    """

    broken_rules: list[Violation] = field(default_factory=list)
    """
    The rules of the ontologies the description breaks, each with the fragment
    breaking it.
    """

    disagreements: list[ViewDisagreement] = field(default_factory=list)
    """
    Where two views of the description say different things of when something holds.
    """

    asking_comparisons: list[AskingComparison] = field(default_factory=list)
    """
    For each view, and each change the kinds make to a view, that a second asking is
    kept of: what the two askings state alike and apart.
    """

    @property
    def stereotype(self) -> ActionStereotype:
        """
        The description itself, which the queries of the views are asked of.
        """
        return self.kept.stereotype

    def part_holding(self, *, fragment: DescriptionEntity) -> DesignatorPart:
        """
        :param fragment: A fragment of the description.
        :return: The fragment with its origin.
        """
        return next(part for part in self.parts if part.fragment is fragment)

    def parts_of_view(self, *, view_name: str) -> list[DesignatorPart]:
        """
        :param view_name: The name of a view.
        :return: The parts stated in that view, for the action in general and for the
            kinds.
        """
        part = variable(DesignatorPart, domain=self.parts)
        return list(an(entity(part).where(part.view_name == view_name)).evaluate())

    def parts_added_by_kinds(self) -> list[DesignatorPart]:
        """
        :return: The parts holding only for the kinds the request names.
        """
        part = variable(DesignatorPart, domain=self.parts)
        return list(
            an(entity(part).where(part.added_by_kinds == True)).evaluate()  # noqa: E712
        )

    def fields_given_a_kind(self) -> list[DesignatorField]:
        """
        :return: The fields for whose role the request names a kind.
        """
        stated = variable(DesignatorField, domain=self.fields)
        return list(
            an(entity(stated).where(stated.requested_kind != None)).evaluate()  # noqa: E711
        )

    def fields_tied_by(self, *, tie: FieldLinkKind) -> list[DesignatorField]:
        """
        :param tie: A way a field belongs to a role or a quantity.
        :return: The fields tied that way, such as those taking a quantity's value.
        """
        stated = variable(DesignatorField, domain=self.fields)
        return list(an(entity(stated).where(stated.tie == tie)).evaluate())

    def parts_stated_only_once(self) -> list[DesignatorPart]:
        """
        :return: The parts a second asking of their view does not state: the weaker
            hypotheses among those asked for twice.
        """
        part = variable(DesignatorPart, domain=self.parts)
        return list(
            an(entity(part).where(part.stated_twice == False)).evaluate()  # noqa: E712
        )

    def parts_graded(self, *, grade: EvidenceGrade) -> list[DesignatorPart]:
        """
        :param grade: A way of being backed.
        :return: The parts backed that way, such as what the ontologies state or what
            a model generated.
        """
        part = variable(DesignatorPart, domain=self.parts)
        return list(an(entity(part).where(part.grade == grade)).evaluate())


# %% building designators
@dataclass(kw_only=True)
class ComprehensiveDesignators:
    """
    Gives the comprehensive designator of an action, having a model write what of it is
    not kept.
    """

    specialisations: Specialisations
    """
    Gives the descriptions, in general and for kinds; its
    :attr:`Specialisations.general_views` are the views a designator holds.
    """

    view_askings: ViewAskings | None = None
    """
    Gives the second askings that are kept; ``None`` where a designator is to say
    nothing of how its askings agree.
    """

    def designator(
        self, *, action_class_name: str, kinds: RequestedKinds | None = None
    ) -> ComprehensiveDesignator:
        """
        :param action_class_name: The name of the class of an executed action.
        :param kinds: The kinds a request names; ``None`` for the action in general.
        :return: The designator of the action: every view of it and, for kinds, what
            they change of each, read as one, with what is not settled of it. No
            model is asked for a second asking.
        :raises PartWithoutOrigin: When a kept slice does not record what it stated.
        """
        knowledge = self.specialisations.knowledge
        views = self.specialisations.general_views
        if kinds is None:
            kept = knowledge.current_description(
                action_class_name=action_class_name, description_slices=list(views)
            )
        else:
            kept = NarrowedReading(
                vocabulary=knowledge.writer.profiles.queries.vocabulary
            ).narrowed(
                kept=self.specialisations.current_specialisation(
                    action_class_name=action_class_name, kinds=kinds, views=views
                )
            )
        comparisons = self._kept_comparisons(
            action_class_name=action_class_name, kinds=kinds
        )
        assessment = knowledge.writer.suite.assess(stereotype=kept.stereotype)
        profiles = knowledge.writer.profiles
        profile = profiles.profile_of(action_class_name=action_class_name)
        return ComprehensiveDesignator(
            requested_kinds=kinds,
            kept=kept,
            parts=self._parts(
                kept=kept, stated_twice=self._stated_twice(comparisons=comparisons)
            ),
            fields=DesignatorFields(
                stereotype=kept.stereotype,
                profile=profile,
                vocabulary=profiles.queries.vocabulary,
                requested_kinds=kinds,
            ).fields(),
            field_names_left_out=[
                excluded.python_field_name for excluded in profile.excluded_fields
            ],
            open_parts=assessment.open_parts,
            broken_rules=assessment.faults,
            disagreements=ViewAgreement(stereotype=kept.stereotype).disagreements(),
            asking_comparisons=comparisons,
        )

    # %% how the askings agree
    def _kept_comparisons(
        self, *, action_class_name: str, kinds: RequestedKinds | None
    ) -> list[AskingComparison]:
        """
        :return: The comparison of two askings for every view of the designator, and
            for kinds every change of a view, that a second asking is kept of.
        """
        if self.view_askings is None:
            return []
        views = self.specialisations.general_views
        found = [
            self.view_askings.kept_comparison(
                action_class_name=action_class_name, description_slice=view
            )
            for view in views
        ]
        if kinds is not None:
            narrowable = [view.name for view in SpecialisationViews.narrowed_views]
            changes = KindsAskings.from_view_askings(
                askings=self.view_askings,
                specialisations=self.specialisations,
                kinds=kinds,
            )
            found.extend(
                changes.kept_comparison(
                    action_class_name=action_class_name, description_slice=view
                )
                for view in views
                if view.name in narrowable
            )
        return [compared for compared in found if compared is not None]

    @staticmethod
    def _stated_twice(*, comparisons: list[AskingComparison]) -> dict[str, bool]:
        """
        :return: For each fragment of a kept asking that was compared, by its name,
            whether the second asking states what it states.
        """
        stated_twice: dict[str, bool] = {}
        for compared in comparisons:
            first = compared.first.kept.stereotype
            for fragment in compared.stated_by_both:
                stated_twice[first.identifier(fragment=fragment)] = True
            for fragment in compared.only_in_first:
                stated_twice[first.identifier(fragment=fragment)] = False
        return stated_twice

    # %% where the parts come from
    def _parts(
        self, *, kept: KeptDescription, stated_twice: Mapping[str, bool]
    ) -> list[DesignatorPart]:
        """
        :param stated_twice: Whether a second asking states what a fragment states,
            by the fragment's name, for the fragments that were compared.
        :return: Every fragment of the description with its origin: the slice that
            records its name, or the ontologies for what they state of the action.
        :raises PartWithoutOrigin: When neither holds for a fragment.
        """
        stated_by_ontologies = set(
            ActionStereotypes(profiles=self.specialisations.knowledge.writer.profiles)
            .stated_stereotype(action_class_name=kept.record.action_class_name)
            .identifiers.values()
        )
        slice_stating = {
            name: written
            for written in kept.record.slices
            for name in written.stated_names
        }
        parts = []
        for name, fragment in kept.stereotype.fragments_by_identifier().items():
            if name not in slice_stating and name not in stated_by_ontologies:
                raise PartWithoutOrigin(
                    part_name=name, action_class_name=kept.record.action_class_name
                )
            parts.append(
                self._part(
                    fragment=fragment,
                    part_name=name,
                    written=slice_stating.get(name),
                    grade=kept.record.grade,
                    stated_twice=stated_twice.get(name),
                )
            )
        return parts

    @staticmethod
    def _part(
        *,
        fragment: DescriptionEntity,
        part_name: str,
        written: SliceRecord | None,
        grade: EvidenceGrade,
        stated_twice: bool | None,
    ) -> DesignatorPart:
        """
        :param written: The slice recording the fragment; ``None`` for a fragment
            the ontologies state.
        :param grade: How what the slices state is backed.
        :param stated_twice: Whether a second asking states what the fragment
            states; ``None`` where that is not known.
        :return: The fragment with its origin.
        """
        if written is None:
            return DesignatorPart(
                fragment=fragment,
                part_name=part_name,
                view_name=None,
                stated_by=None,
                added_by_kinds=False,
                grade=EvidenceGrade.DEFINED,
            )
        return DesignatorPart(
            fragment=fragment,
            part_name=part_name,
            view_name=written.slice_name.removesuffix(SpecialisationSuffix.FOR_KINDS),
            stated_by=written.client_identity,
            added_by_kinds=written.slice_name.endswith(SpecialisationSuffix.FOR_KINDS),
            grade=grade,
            stated_twice=stated_twice,
        )
