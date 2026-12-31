"""
Semantic annotations that a household needs and the semantic digital twin does not have yet.  They are built from its
own mixins, so that whatever works with its annotations works with these.  Nothing in CRAM is changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from semantic_digital_twin.semantic_annotations.mixins import (
    HasFillLevel,
    HasRootBody,
    HasRootRegion,
    HasSupportingSurface,
)
from semantic_digital_twin.semantic_annotations.part_whole.container_parts import (
    HasBottleCap,
)
from semantic_digital_twin.semantic_annotations.part_whole.furniture_parts import (
    HasHandle,
    HasRim,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Container,
    DrinkingContainer,
    Furniture,
    Tableware,
)
from semantic_digital_twin.world_description.world_modification import (
    synchronized_attribute_modification,
)

# Things ------------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class Glass(HasRim, DrinkingContainer):
    """A drinking vessel without a handle."""


@dataclass(eq=False, kw_only=True)
class PaperCup(HasRim, DrinkingContainer):
    """A thin cup that is thrown away after use."""


@dataclass(eq=False, kw_only=True)
class Jug(HasHandle, Container, Tableware):
    """A tall vessel with a handle, for pouring."""


@dataclass(eq=False, kw_only=True)
class Carafe(Container, Tableware):
    """A tall vessel without a handle, for water or wine."""


@dataclass(eq=False, kw_only=True)
class Jar(Container, HasBottleCap):
    """A wide container with a lid that is screwed on, for food that keeps."""


@dataclass(eq=False, kw_only=True)
class JamJar(Jar):
    """A jar with jam in it."""


@dataclass(eq=False, kw_only=True)
class BreadBasket(HasHandle, Tableware):
    """A small basket that bread is served in."""


# Places ------------------------------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class CutleryTray(HasSupportingSurface):
    """An open tray with compartments for knives, forks and spoons."""


@dataclass(eq=False, kw_only=True)
class Trolley(Furniture, HasSupportingSurface):
    """A small table on wheels."""


@dataclass(eq=False, kw_only=True)
class DescribedSurface(HasSupportingSurface):
    """Something things are put down on, for which there is no annotation but a word."""

    description: str
    """What people call it, such as side board."""


@dataclass(eq=False, kw_only=True)
class NamedSpot(HasRootRegion):
    """
    A place on a surface that has a name, such as 'seat 1, right'.  What stands in its region is at that spot.
    """

    label: str
    """What it is called."""


# What else is to be said of a body -------------------------------------------------------


@dataclass(eq=False, kw_only=True)
class Contents(HasFillLevel):
    """
    How much is in a container.  Annotates the same body as the container itself, since the containers of the
    semantic digital twin have no fill level of their own.
    """


@dataclass(eq=False, kw_only=True)
class HouseholdState(HasRootBody):
    """
    How something is at the moment, as far as housework goes.  Annotates the same body as whatever it is.  None says
    that nobody has looked.
    """

    used: bool | None = field(default=None, hash=False)
    """Whether somebody has eaten from it or worked with it."""
    broken: bool | None = field(default=None, hash=False)
    clean: bool | None = field(default=None, hash=False)
    material: str | None = field(default=None, hash=False)
    """The word for what it is made of, if somebody has seen that."""
    has_handle: bool | None = field(default=None, hash=False)
    """
    Whether it has a handle, if somebody has looked for one.  A missing handle in the semantic digital twin only says
    that none was found yet.
    """

    @synchronized_attribute_modification
    def note(self, **found: bool | str | None) -> None:
        """Somebody looked.  The change is recorded, so that it reaches every copy of the world."""
        for name, value in found.items():
            setattr(self, name, value)
