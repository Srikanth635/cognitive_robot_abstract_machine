"""
The dependencies between an action's quantities as they are known: asked of a model once
and kept, then read from what was kept.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.general_knowledge.generation.store import (
    GeneratedDependencies,
    HypothesisStore,
)
from llm_reasoner.general_knowledge.generation.writer import DependencyWriter


# %% the knowledge
@dataclass(kw_only=True)
class DependencyKnowledge:
    """
    Gives the dependencies between an action's quantities, asking a model only when no
    hypothesis is kept for the action and the version of its profile.
    """

    writer: DependencyWriter
    """
    Has a model state the dependencies when none are kept.
    """

    store: HypothesisStore
    """
    Where the hypotheses are kept.
    """

    def current_hypothesis(self, *, action_class_name: str) -> GeneratedDependencies:
        """
        :param action_class_name: The name of the class of an executed action.
        :return: The newest hypothesis kept for the action and the version its profile
            states now; one a model is asked for and that is then kept, when there is
            none.
        :raises ActionWithoutProfile: When no shipped profile describes the action.
        :raises AnswerRepairsExhausted: When the model's statement is refused after
            the repairs allowed.
        """
        profile = self.writer.profiles.profile_of(action_class_name=action_class_name)
        record = self.store.latest_record(
            action_class_name=action_class_name, ontology_version=profile.version
        )
        if record is not None:
            return self.store.get(record_id=record.record_id)
        written = self.writer.write(action_class_name=action_class_name)
        self.store.put(hypothesis=written)
        return written
