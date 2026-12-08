"""
A seat: a place at a table where one person sits, marked in a world without a body.
"""

from __future__ import annotations

from dataclasses import dataclass

from semantic_digital_twin.semantic_annotations.mixins import HasRootRegion


# %% the seat
@dataclass(eq=False, kw_only=True)
class Seat(HasRootRegion):
    """
    A place at a table where one person sits.

    Its region lies where the person's side of the table top ends, and the x axis of the
    region points the way the person faces.
    """
