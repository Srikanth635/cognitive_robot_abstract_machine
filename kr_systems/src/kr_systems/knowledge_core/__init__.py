"""
What the knowledge systems have in common, and nothing that any of them knows: how a language model is asked, how its answers are checked and
kept, that they stay hypotheses, and how everything is queried.  A new system builds on :class:`KnowledgeSystem`.  See the README.
"""

from .basic_facts import (
    BasicFact,
    BasicFacts,
    Claim,
    Extent,
    GoesByBasicFacts,
    IsDisputed,
    OneOf,
    Rank,
    RankOf,
    SettledFact,
    Side,
    TellsBasicFacts,
)
from .contracts import Call, Contract, Model, Question, Settled, Usage, settle
from .errors import DamagedFile, KnowledgeError, NoAnswer, NobodyThere, Unreadable
from .forms import NUMBER, TEXT, list_of, one_of, record, violations
from .happenings import IN_THE_HAND, Happening, contradictions
from .learned import Learned, write_json
from .models import Claude, Journal, Prepared, Recorded
from .predicates import IsHypothesis, SaidBy, StandingOf, TrustOf, ValueOf, YesOrNo, made
from .statements import Evidence, Standing, Statement, Trust
from .surprises import Surprise, Suspected
from .systems import Asking, InUse, KnowledgeSystem
from .unknown import DOES_NOT_APPLY, NOT_KNOWN, DoesNotApply, NotKnown
from .world_facts import FactSource, GivenFacts, Moment, NobodyGaveThatFact, TellsItsSource, WorldFact, WorldFacts

__all__ = [
    "DOES_NOT_APPLY", "NOT_KNOWN", "NUMBER", "TEXT", "Asking", "Call", "Claude", "Contract", "DamagedFile", "DoesNotApply", "Evidence", "InUse",
    "IsHypothesis", "Journal", "KnowledgeError", "KnowledgeSystem", "Learned", "Model", "NoAnswer", "NobodyThere", "NotKnown", "Prepared",
    "Question", "Recorded", "SaidBy", "Settled", "Standing", "StandingOf", "Statement", "Trust", "TrustOf", "Unreadable", "Usage", "ValueOf", "YesOrNo", "list_of",
    "made", "one_of", "record", "settle", "violations", "write_json",
    "BasicFact", "BasicFacts", "Claim", "Extent", "GoesByBasicFacts", "IsDisputed", "OneOf", "Rank", "RankOf", "SettledFact", "Side", "Surprise", "Suspected", "TellsBasicFacts",
    "IN_THE_HAND", "Happening", "contradictions",
    "FactSource", "GivenFacts", "Moment", "NobodyGaveThatFact", "TellsItsSource", "WorldFact", "WorldFacts",
]  # fmt: skip
