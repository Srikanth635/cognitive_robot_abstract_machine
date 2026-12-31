"""
Where the frames meet Coraplex: one of its underspecified action designators goes in, and out comes what the frames know
about its open fields.  Only this package knows what the actions of Coraplex and their fields are called, and it knows
them by name only.  It does not import Coraplex, and Coraplex does not know of it.
"""

from kr_systems.knowledge_systems.frames.coraplex.advice import Advice, FieldAdvice
from kr_systems.knowledge_systems.frames.coraplex.advisor import DesignatorAdvisor
from kr_systems.knowledge_systems.frames.coraplex.correspondence import (
    TRANSLATIONS,
    Composite,
    RoleField,
    Translation,
    check_against,
)
from kr_systems.knowledge_systems.frames.coraplex.designators import Designator, DesignatorField, State
from kr_systems.knowledge_systems.frames.coraplex.exceptions import DesignatorError
from kr_systems.knowledge_systems.frames.coraplex.outcome import Expected, Finding, Outcome, Verdict

__all__ = [
    "TRANSLATIONS",
    "Advice",
    "Composite",
    "Designator",
    "DesignatorAdvisor",
    "DesignatorError",
    "DesignatorField",
    "Expected",
    "FieldAdvice",
    "Finding",
    "Outcome",
    "RoleField",
    "State",
    "Translation",
    "Verdict",
    "check_against",
]
