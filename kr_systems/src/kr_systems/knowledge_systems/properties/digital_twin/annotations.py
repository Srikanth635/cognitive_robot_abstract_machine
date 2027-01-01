"""
An annotation for what the semantic digital twin has no place for yet, such as what something is made of.  It is built from its own mixins,
and nothing in CRAM is changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import synchronized_attribute_modification


@dataclass(eq=False, kw_only=True)
class SeenProperties(HasRootBody):
    """
    What was seen of something, or what somebody said of it.  Annotates the same body as whatever it is.  None says that nobody has looked.
    What the digital twin itself says of this very body counts more.
    Numbers are in the units of the SI, as everything in the semantic digital twin.
    """

    colour: str | None = field(default=None, hash=False)
    """Also for something that is white: a body of which no colour was said is white as well, so that alone says nothing."""
    material: str | None = field(default=None, hash=False)
    weight: float | None = field(default=None, hash=False)
    """In kg, without what is in it, so for a vessel its ``empty_weight``."""
    capacity: float | None = field(default=None, hash=False)
    """In cubic metres."""
    has_handle: bool | None = field(default=None, hash=False)
    flat_top: bool | None = field(default=None, hash=False)
    sharp: bool | None = field(default=None, hash=False)
    fill_level: float | None = field(default=None, hash=False)
    """From 0 to 1."""
    fragile: bool | None = field(default=None, hash=False)
    """If somebody knows better than what follows from the material."""

    @synchronized_attribute_modification
    def note(self, **found: bool | str | float | None) -> None:
        """Somebody looked.  The change is recorded, so that it reaches every copy of the world."""
        for name, value in found.items():
            if name not in type(self).__dataclass_fields__:
                raise AttributeError(f"There is nowhere to note {name!r}.")
            setattr(self, name, value)
