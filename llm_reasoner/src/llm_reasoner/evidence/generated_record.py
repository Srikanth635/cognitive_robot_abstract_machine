"""
Where something a language model stated comes from, kept with it once it is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from llm_reasoner.evidence.evidence_grade import EvidenceGrade


# %% the record
@dataclass(frozen=True, kw_only=True)
class GeneratedRecord:
    """
    Where an accepted statement of a language model comes from.

    .. note:: What the model stated is its own knowledge and stays a hypothesis.
    """

    client_identity: str
    """
    The model that stated it.
    """

    repairs: int
    """
    How many refused statements were sent back before this one was accepted.
    """

    grade: EvidenceGrade = EvidenceGrade.GENERATED
    """
    How what was stated is backed.
    """

    record_id: str = field(default_factory=lambda: uuid4().hex)
    """
    The identifier it is kept and found by.
    """

    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    """
    When it was accepted, as an ISO 8601 timestamp.
    """
