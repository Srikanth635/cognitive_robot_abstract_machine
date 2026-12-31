"""
Where the frames meet Coraplex: one of its underspecified action designators goes in, and out comes what the frames know
about its open fields.  Only this package knows what the actions of Coraplex and their fields are called, and it knows
them by name only.  It does not import Coraplex, and Coraplex does not know of it.
"""

from .advice import Advice, FieldAdvice
from .advisor import DesignatorAdvisor
from .correspondence import (
    TRANSLATIONS,
    Composite,
    RoleField,
    Translation,
    check_against,
)
from .designators import Designator, DesignatorField, State
from .exceptions import DesignatorError
from .outcome import Expected, Finding, Outcome, Verdict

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
