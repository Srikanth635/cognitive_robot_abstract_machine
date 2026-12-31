"""
What stands in a vessel, as the digital twin measures it.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any, Self

from kr_systems.cram_interface.things import HasFillLevel
from kr_systems.cram_interface.world import Body


@dataclass(frozen=True, kw_only=True)
class MeasuredFilling:
    """
    The contents of a vessel whose level the digital twin keeps.
    """

    vessel: HasFillLevel
    """
    The vessel that it is in.
    """

    @classmethod
    def from_thing(cls, *, thing: Any) -> Self | None:
        """
        :return: The filling of a thing, or none if the digital twin keeps no level for
            it.
        """
        if not isinstance(thing, HasFillLevel) or thing.fill_connection is None:
            return None
        return cls(vessel=thing)

    @property
    def level(self) -> float:
        """
        How full the vessel is, from 0 to 1.
        """
        return self.vessel.fill_level

    @property
    def rise(self) -> float:
        """
        How fast the level rises now, in parts of the vessel per second.
        """
        return self.vessel.fill_connection.current_fill_velocity()

    @property
    def contents(self) -> Body:
        """
        The body that stands for what is in the vessel.
        """
        return self.vessel.fill_connection.child
