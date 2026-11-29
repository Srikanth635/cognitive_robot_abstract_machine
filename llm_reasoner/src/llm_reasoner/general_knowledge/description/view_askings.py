"""
Two askings of one view of an action: the view as it is kept, and the same view written
once more into the description as it stood before, by the same model or another.

What both state is told apart from what only one states. The second asking is kept
beside the first and never in its place.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.general_knowledge.description.exceptions import AskingBaseNotKept
from llm_reasoner.general_knowledge.description.fragment_content import (
    FragmentContent,
    SingleStatement,
)
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.slice_writer import SliceWriter
from llm_reasoner.general_knowledge.description.slices import DescriptionSlice
from llm_reasoner.general_knowledge.description.stereotype import ActionStereotypes
from llm_reasoner.general_knowledge.description.store import (
    DescriptionRecord,
    DescriptionStore,
    KeptDescription,
    SliceRecord,
)
from llm_reasoner.ontology.vocabulary.generated.structure.conditions_outcomes import (
    Expression,
)
from llm_reasoner.ontology.vocabulary.generated.structure.participants_relations import (
    ArgumentBinding,
    RelationPattern,
)
from llm_reasoner.ontology.vocabulary.terms import DescriptionEntity


# %% one asking and the comparison of two
@dataclass(frozen=True, kw_only=True)
class ViewAsking:
    """
    One writing of one view into a description.
    """

    kept: KeptDescription
    """
    The description right after the view was written into it.
    """

    stated: list[DescriptionEntity]
    """
    The fragments the view added: those the description did not hold before.
    """

    client_identity: str
    """
    The model that wrote the view.
    """


@dataclass(frozen=True, kw_only=True)
class StatementAgreement:
    """
    How many single statements two askings make alike and apart: what a fragment of a
    class holds in one field, whichever fragment states it.
    """

    stated_by_both: int
    """
    How many single statements both askings make.
    """

    only_in_first: int
    """
    How many only the first asking makes.
    """

    only_in_second: int
    """
    How many only the second asking makes.
    """

    @property
    def share(self) -> float | None:
        """
        The share of the single statements of either asking that both make; ``None``
        where neither makes any.
        """
        counted = self.stated_by_both + self.only_in_first + self.only_in_second
        return self.stated_by_both / counted if counted else None


@dataclass(frozen=True, kw_only=True)
class AskingComparison:
    """
    What two askings of one view state alike and what only one of them states.

    The
    parts of a condition are not counted on their own: a condition is.
    """

    slice_name: str
    """
    The name of the slice asked for twice.
    """

    first: ViewAsking
    """
    The asking that is kept as the description.
    """

    second: ViewAsking
    """
    The asking written beside it.
    """

    stated_by_both: list[DescriptionEntity]
    """
    The fragments of the first asking whose content the second states too.
    """

    only_in_first: list[DescriptionEntity]
    """
    The fragments of the first asking whose content the second does not state.
    """

    only_in_second: list[DescriptionEntity]
    """
    The fragments of the second asking whose content the first does not state.
    """

    statements: StatementAgreement
    """
    The finer comparison: the single statements the askings make alike and apart.
    """

    @property
    def agreement(self) -> float | None:
        """
        The share of the fragments either asking states that both state whole; ``None``
        where neither states anything.
        """
        counted = (
            len(self.stated_by_both)
            + len(self.only_in_first)
            + len(self.only_in_second)
        )
        return len(self.stated_by_both) / counted if counted else None


# %% the slice asked for twice
@dataclass(frozen=True, kw_only=True)
class AskedSlice:
    """
    A slice two askings of which are compared, with the kept description holding it.
    """

    record: DescriptionRecord
    """
    The record of the kept description, which holds the slice.
    """

    description_slice: DescriptionSlice
    """
    The slice asked for twice.
    """

    def slice_names(self) -> list[str]:
        """
        :return: The names of the slices the kept description held when the slice was
            written into it, in order, and then the name of the slice itself.
        """
        written = [recorded.slice_name for recorded in self.record.slices]
        return written[: written.index(self.description_slice.name) + 1]


# %% asking twice
@dataclass(kw_only=True)
class ViewAskings:
    """
    Has a view of an action written a second time and compares it with the kept one.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the kept description, having the view written where it is not kept yet.
    """

    second_writer: SliceWriter
    """
    Has a model write the view the second time: the same model or another.
    """

    second_store: DescriptionStore
    """
    Where the second askings are kept, apart from the descriptions themselves.
    """

    def comparison(
        self, *, action_class_name: str, description_slice: DescriptionSlice
    ) -> AskingComparison:
        """
        :param action_class_name: The name of the class of an executed action.
        :param description_slice: The view to compare two askings of.
        :return: What the kept asking and a second asking state alike and apart; the
            second is written by a model where none is kept.
        :raises AskingBaseNotKept: When the description as it stood before the slice
            was first written is not kept.
        """
        asked = self._asked_slice(
            action_class_name=action_class_name, description_slice=description_slice
        )
        return self._compared_askings(
            asked=asked, second=self._second_asking(asked=asked)
        )

    def kept_comparison(
        self, *, action_class_name: str, description_slice: DescriptionSlice
    ) -> AskingComparison | None:
        """
        :param action_class_name: The name of the class of an executed action.
        :param description_slice: The view to compare two askings of.
        :return: What :meth:`comparison` gives where a second asking is kept;
            ``None`` where none is, and no model is asked for one.
        """
        asked = self._asked_slice(
            action_class_name=action_class_name, description_slice=description_slice
        )
        kept = self._latest_record(
            store=self.second_store,
            record=asked.record,
            slice_names=asked.slice_names(),
        )
        if kept is None:
            return None
        return self._compared_askings(
            asked=asked,
            second=self._asking(
                store=self.second_store,
                record=asked.record,
                slice_names=asked.slice_names(),
            ),
        )

    @property
    def kept_store(self) -> DescriptionStore:
        """
        Where the first askings and the descriptions they were written into are kept.
        """
        return self.knowledge.store

    def _asked_slice(
        self, *, action_class_name: str, description_slice: DescriptionSlice
    ) -> AskedSlice:
        """
        :param action_class_name: The name of the class of an executed action.
        :param description_slice: The view to compare two askings of.
        :return: The slice asked for twice with the record of the kept description
            holding it, which a model writes the slice into where it is not kept.
        """
        return AskedSlice(
            record=self.knowledge.current_description(
                action_class_name=action_class_name,
                description_slices=[description_slice],
            ).record,
            description_slice=description_slice,
        )

    def _compared_askings(
        self, *, asked: AskedSlice, second: ViewAsking
    ) -> AskingComparison:
        """
        :param asked: The slice asked for twice.
        :param second: The second asking of it.
        :return: What the kept asking and the second asking state alike and apart.
        """
        first = self._asking(
            store=self.kept_store, record=asked.record, slice_names=asked.slice_names()
        )
        in_first = self._contents(asking=first)
        in_second = self._contents(asking=second)
        made_by_first = self._single_statements(asking=first)
        made_by_second = self._single_statements(asking=second)
        return AskingComparison(
            slice_name=asked.description_slice.name,
            first=first,
            second=second,
            stated_by_both=[
                stated
                for stated, content in in_first
                if content in {other for _, other in in_second}
            ],
            only_in_first=[
                stated
                for stated, content in in_first
                if content not in {other for _, other in in_second}
            ],
            only_in_second=[
                stated
                for stated, content in in_second
                if content not in {other for _, other in in_first}
            ],
            statements=StatementAgreement(
                stated_by_both=len(made_by_first & made_by_second),
                only_in_first=len(made_by_first - made_by_second),
                only_in_second=len(made_by_second - made_by_first),
            ),
        )

    # %% the two askings
    def _second_asking(self, *, asked: AskedSlice) -> ViewAsking:
        """
        :param asked: The slice asked for twice.
        :return: The second asking of the slice: the one kept, or one a model writes
            now into the description as it stood before the slice, which is then kept.
        """
        slice_names = asked.slice_names()
        kept = self._latest_record(
            store=self.second_store, record=asked.record, slice_names=slice_names
        )
        if kept is None:
            base = self._description_holding(
                record=asked.record, slice_names=slice_names[:-1]
            )
            written = self.second_writer.write(
                stereotype=base.stereotype, description_slice=asked.description_slice
            )
            self.second_store.put(
                description=KeptDescription(
                    record=base.record.extended_by(
                        written=SliceRecord.from_written_slice(
                            written=written, stereotype=base.stereotype
                        )
                    ),
                    stereotype=base.stereotype,
                )
            )
        return self._asking(
            store=self.second_store, record=asked.record, slice_names=slice_names
        )

    def _asking(
        self,
        *,
        store: DescriptionStore,
        record: DescriptionRecord,
        slice_names: list[str],
    ) -> ViewAsking:
        """
        :param store: The store keeping the asking.
        :param record: A record of the action and profile version asked about.
        :param slice_names: The names of the slices up to and including the one
            asked about.
        :return: The asking of the last of those slices kept in the store: the
            description holding exactly those slices, with the fragments it holds
            beyond the description holding all but the last.
        """
        after = self._latest_record(store=store, record=record, slice_names=slice_names)
        if after is None:
            raise AskingBaseNotKept(
                slice_name=slice_names[-1],
                action_class_name=record.action_class_name,
                slice_names_before=slice_names,
            )
        held_before = self._description_holding(
            record=record, slice_names=slice_names[:-1]
        ).stereotype.fragments_by_identifier()
        described = store.get(record_id=after.record_id)
        return ViewAsking(
            kept=described,
            stated=[
                fragment
                for name, fragment in described.stereotype.fragments_by_identifier().items()
                if name not in held_before
            ],
            client_identity=after.slices[-1].client_identity,
        )

    def _description_holding(
        self, *, record: DescriptionRecord, slice_names: list[str]
    ) -> KeptDescription:
        """
        :param record: A record of the action and profile version asked about.
        :param slice_names: The names of slices, in the order they were written.
        :return: The description of the action holding exactly those slices, read
            anew from where the descriptions are kept; for no slice, what the
            ontologies state of the action.
        :raises AskingBaseNotKept: When no such description is kept.
        """
        if not slice_names:
            return KeptDescription(
                record=DescriptionRecord(
                    action_class_name=record.action_class_name,
                    ontology_iri=record.ontology_iri,
                    ontology_version=record.ontology_version,
                ),
                stereotype=ActionStereotypes(
                    profiles=self.knowledge.writer.profiles
                ).stated_stereotype(action_class_name=record.action_class_name),
            )
        before = self._latest_record(
            store=self.kept_store, record=record, slice_names=slice_names
        )
        if before is None:
            raise AskingBaseNotKept(
                slice_name=slice_names[-1],
                action_class_name=record.action_class_name,
                slice_names_before=slice_names,
            )
        return self.kept_store.get(record_id=before.record_id)

    def _latest_record(
        self,
        *,
        store: DescriptionStore,
        record: DescriptionRecord,
        slice_names: list[str],
    ) -> DescriptionRecord | None:
        """
        :param store: A store.
        :param record: A record of the action and profile version asked about.
        :param slice_names: The names of slices, in the order they were written.
        :return: The newest record in the store of a description of that action and
            version holding exactly those slices; ``None`` when none is kept.
        """
        return store.latest_record_holding(
            action_class_name=record.action_class_name,
            ontology_version=record.ontology_version,
            slice_names=slice_names,
        )

    # %% what an asking states
    def _reader(self, *, asking: ViewAsking) -> FragmentContent:
        """
        :return: A reader of what the fragments of the asking state, which names the
            fragments the description held before the asking.
        """
        stated = {id(fragment) for fragment in asking.stated}
        named = asking.kept.stereotype.fragments_by_identifier()
        return FragmentContent(
            vocabulary=self.knowledge.writer.profiles.queries.vocabulary,
            given_names={
                id(fragment): name
                for name, fragment in named.items()
                if id(fragment) not in stated
            },
        )

    @staticmethod
    def _compared(*, asking: ViewAsking) -> list[DescriptionEntity]:
        """
        :return: The fragments the asking stated that are compared on their own: all
            but the parts of a condition.
        """
        return [
            fragment
            for fragment in asking.stated
            if not isinstance(fragment, (Expression, RelationPattern, ArgumentBinding))
        ]

    def _contents(
        self, *, asking: ViewAsking
    ) -> list[tuple[DescriptionEntity, object]]:
        """
        :return: Each compared fragment of the asking with what it states.
        """
        reader = self._reader(asking=asking)
        return [
            (fragment, reader.content(fragment=fragment))
            for fragment in self._compared(asking=asking)
        ]

    def _single_statements(self, *, asking: ViewAsking) -> set[SingleStatement]:
        """
        :return: Every single statement the compared fragments of the asking make.
        """
        reader = self._reader(asking=asking)
        return {
            made
            for fragment in self._compared(asking=asking)
            for made in reader.single_statements(fragment=fragment)
        }
