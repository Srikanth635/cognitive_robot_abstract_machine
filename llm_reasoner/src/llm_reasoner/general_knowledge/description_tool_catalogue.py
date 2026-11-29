"""
Every tool reading the description of an action: one group per view a model writes, and
the tool saying what is not written yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.general_knowledge.causal_tools import CausalToolCatalogue
from llm_reasoner.general_knowledge.description.knowledge import DescriptionKnowledge
from llm_reasoner.general_knowledge.description.specialisation import Specialisations
from llm_reasoner.general_knowledge.description_tools import ListOpenDescriptionParts
from llm_reasoner.general_knowledge.dynamical_model_tools import (
    DynamicalModelToolCatalogue,
)
from llm_reasoner.general_knowledge.failure_tools import FailureToolCatalogue
from llm_reasoner.general_knowledge.frame_tools import FrameToolCatalogue
from llm_reasoner.general_knowledge.force_dynamic_tools import (
    ForceDynamicToolCatalogue,
)
from llm_reasoner.general_knowledge.goal_tools import GoalToolCatalogue
from llm_reasoner.general_knowledge.joined_tools import JoinedToolCatalogue
from llm_reasoner.general_knowledge.image_schema_tools import (
    ImageSchemaToolCatalogue,
)
from llm_reasoner.general_knowledge.phase_tools import PhaseToolCatalogue
from llm_reasoner.general_knowledge.tools import GeneralKnowledgeTool
from llm_reasoner.general_knowledge.view_agreement_tools import (
    ListViewDisagreements,
)


# %% the catalogue
@dataclass(kw_only=True)
class DescriptionToolCatalogue:
    """
    The tools reading the views of an action's description.
    """

    knowledge: DescriptionKnowledge
    """
    Gives the descriptions the tools answer from.
    """

    specialisations: Specialisations | None = None
    """
    Gives the descriptions for the kinds a request names; ``None`` where the tools
    answer of actions in general only.
    """

    def tools(self) -> list[GeneralKnowledgeTool]:
        """
        :return: The tools of the phase view, of the force-dynamic view, of the
            image-schema view, of the causal view, of the goals and objectives, of
            failure and recovery, of the physical and dynamical model and of the
            frame, the tools answering from every view at once, the tool saying which
            parts of a description are still open and the tool saying where its views
            disagree.
        """
        return [
            *PhaseToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *ForceDynamicToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *ImageSchemaToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *CausalToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *GoalToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *FailureToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *DynamicalModelToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *FrameToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            *JoinedToolCatalogue(
                knowledge=self.knowledge, specialisations=self.specialisations
            ).tools(),
            ListOpenDescriptionParts(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            ),
            ListViewDisagreements(
                profiles=self.knowledge.writer.profiles, knowledge=self.knowledge
            ),
        ]
