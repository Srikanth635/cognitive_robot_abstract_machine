"""
A pouring with several views written into one stereotype, for the tests of what views
say of one another: the phase view written by hand, and the causal view and the failures
and recoveries written by a model stating them.
"""

from __future__ import annotations

from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.profiles import ActionProfiles

from .pouring_causal_model import CausalName, causal_statement
from .pouring_failures import failure_statement
from .pouring_phase_view import PouringPhaseView
from .tested_slices import stated_pouring, writer_stating


# %% the statements
def failures_resuming(phases: PouringPhaseView) -> dict:
    """
    :return: The statement of failures and recoveries, its recovery from no flow
        resuming through the recovery transition of the phase view. Where the
        stereotype holds the causal view, tilting too far refers to the cause of the
        link by which it spills and is associated with that link.
    """
    stereotype = phases.stereotype
    link = stereotype.fragments_by_identifier().get(CausalName.OVERTILT_SPILLS)
    return failure_statement(
        stereotype.identifier(fragment=phases.tilting_further),
        None if link is None else stereotype.identifier(fragment=link.antecedent),
    )


# %% the stereotypes
def phases_with_causes(
    profiles: ActionProfiles, suite: StereotypeSuite
) -> PouringPhaseView:
    """
    :return: A new pouring with its phase view written by hand and its causal view
        written into the same stereotype by a model stating it.
    """
    phases = PouringPhaseView(stereotype=stated_pouring(profiles))
    writer_stating(profiles, suite, [causal_statement()]).write(
        stereotype=phases.stereotype, description_slice=DescriptionViews.causal_model
    )
    return phases


def phases_with_causes_and_failures(
    profiles: ActionProfiles, suite: StereotypeSuite
) -> PouringPhaseView:
    """
    :return: A new pouring with its phase view written by hand, and its causal view
        and its failures and recoveries written into the same stereotype by a model
        stating them.
    """
    phases = phases_with_causes(profiles, suite)
    writer_stating(profiles, suite, [failures_resuming(phases)]).write(
        stereotype=phases.stereotype,
        description_slice=DescriptionViews.failure_and_recovery,
    )
    return phases
