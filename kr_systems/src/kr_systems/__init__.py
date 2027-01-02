"""
Knowledge systems that tell a robot how to carry out an action with care, and the planner
and the language model backend that use them.

What all of them share lies here: how a language model is asked, how its answers are
checked and kept, that they stay hypotheses, and how everything is queried.
"""

from kr_systems._version import __version__
from kr_systems.basic_facts import (
    BasicFact,
    BasicFacts,
    Claim,
    Extent,
    GoesByBasicFacts,
    IsDisputed,
    IsStrained,
    OneOf,
    Rank,
    RankOf,
    SettledFact,
    Side,
    TellsBasicFacts,
    TellsFamilies,
)
from kr_systems.contracts import Call, Contract, Model, Question, Settled, Usage, settle
from kr_systems.errors import DamagedFile, KnowledgeError, NoAnswer, NobodyThere, NotDescribed, Unreadable
from kr_systems.finding_out import Answer, Finding, FindsOut, Step, Trial
from kr_systems.finding_out_actions import ActionFinding, FindsOutActions, TellsActions
from kr_systems.forms import NUMBER, TEXT, list_of, one_of, record, violations
from kr_systems.happenings import IN_THE_HAND, Happening, contradictions
from kr_systems.learned import Learned, write_json
from kr_systems.models import Claude, Journal, Prepared, Recorded
from kr_systems.predicates import IsHypothesis, SaidBy, StandingOf, TrustOf, ValueOf, YesOrNo, made
from kr_systems.statements import Evidence, Standing, Statement, Trust
from kr_systems.surprises import Surprise, Suspected
from kr_systems.systems import Asking, InUse, KnowledgeSystem
from kr_systems.unknown import DOES_NOT_APPLY, NOT_KNOWN, DoesNotApply, NotKnown, UnknownHasNoOrder
from kr_systems.world_facts import CanChangeUnnoticed, ChangesWith, FactSource, GivenFacts, Moment, NobodyGaveThatFact, StaysWhileThingsMove, TellsItsSource, WorldFact, WorldFacts

__all__ = [
    "DOES_NOT_APPLY", "NOT_KNOWN", "NUMBER", "TEXT", "Asking", "Call", "Claude", "Contract", "DamagedFile", "DoesNotApply", "Evidence", "InUse",
    "IsHypothesis", "Journal", "KnowledgeError", "KnowledgeSystem", "Learned", "Model", "NoAnswer", "NobodyThere", "NotKnown", "Prepared",
    "Question", "Recorded", "SaidBy", "Settled", "Standing", "StandingOf", "Statement", "Trust", "TrustOf", "UnknownHasNoOrder", "Unreadable", "Usage", "ValueOf", "YesOrNo", "list_of",
    "made", "one_of", "record", "settle", "violations", "write_json",
    "BasicFact", "BasicFacts", "Claim", "Extent", "GoesByBasicFacts", "IsDisputed", "IsStrained", "OneOf", "Rank", "RankOf", "SettledFact", "Side", "Surprise", "Suspected", "TellsBasicFacts", "TellsFamilies",
    "ActionFinding", "Answer", "Finding", "FindsOut", "FindsOutActions", "NotDescribed", "Step", "TellsActions", "Trial",
    "IN_THE_HAND", "Happening", "contradictions",
    "CanChangeUnnoticed", "ChangesWith", "FactSource", "GivenFacts", "Moment", "NobodyGaveThatFact",
    "StaysWhileThingsMove", "TellsItsSource", "WorldFact", "WorldFacts",
]  # fmt: skip
