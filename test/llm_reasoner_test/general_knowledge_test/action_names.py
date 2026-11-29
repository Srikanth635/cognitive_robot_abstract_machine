"""
The names of the classes of executed action the general knowledge tests ask about.
"""

from __future__ import annotations

from enum import StrEnum


# %% names
class ActionName(StrEnum):
    """
    Names of classes of executed action, as a question about an action gives them.
    """

    POURING = "PouringAction"
    """
    An action whose profile states roles, quantities and kinds of phase.
    """

    PICK_UP = "PickUpAction"
    """
    An action whose profile states roles only.
    """

    UNDESCRIBED = "NoSuchAction"
    """
    A name no profile describes.
    """
