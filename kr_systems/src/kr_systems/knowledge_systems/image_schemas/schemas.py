"""
The image schemas themselves.  This list and what follows from each schema are from the literature, so they are written down here and no model is asked about
them.  Which schemas an event has, and between whom, is what a model says, see ``questions.py``.

*Is-a* is inheritance: whatever supports or links also touches, so ``variable(Contact, event.schemas)`` finds those too.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from kr_systems import Evidence, Statement

from kr_systems.knowledge_systems.image_schemas.words import (
    DHANABALACHANDRAN_2022,
    HEDBLOM_2019,
    HEDBLOM_2021,
    JOHNSON_1987,
    LAKOFF_1987,
    MANDLER_2014,
    OURS,
    POMARLAN_2023,
    POMARLAN_2024,
    Way,
)  # fmt: skip


@dataclass(frozen=True, kw_only=True)
class Law(Statement):
    """Something that holds whatever the participants are."""

    says: str
    source: str
    """The paper it is from, or ours."""


CONTENTS_MOVE_ALONG = Law(says="what is in a container goes where the container goes", source=HEDBLOM_2021)
LINKED_MOVE_ALONG = Law(says="what happens to one of two linked things happens to the other", source=HEDBLOM_2021)
SUPPORTED_MOVE_ALONG = Law(says="what is supported goes where its support goes", source=HEDBLOM_2021)
PARTS_MOVE_ALONG = Law(says="a part goes where the whole goes, but not the other way round", source=OURS)
CONTAINMENT_IS_TRANSITIVE = Law(says="what is in something that is in a container is in that container too", source=POMARLAN_2023)
IN_AND_OUT_NEEDS_AN_OPENING = Law(says="to go into or out of a container, it has to have a free opening", source=POMARLAN_2023)
FALLING_NEEDS_ABOVE = Law(says="what falls into or onto something comes from above it", source=POMARLAN_2023)
SUPPORT_PREVENTS_FALLING = Law(says="what is supported does not fall", source=POMARLAN_2024)
A_CHANGE_NEEDS_A_MOVEMENT = Law(says="two things only come together or apart if one of them moves", source=HEDBLOM_2019)
HELD_IS_SUPPORTED = Law(says="what a hand holds, and nothing else carries, is supported by the hand", source=DHANABALACHANDRAN_2022)
COVERED_IS_CLOSED = Law(says="what is covered has no free opening", source=OURS)
RUNNING_OUT_NEEDS_TILTING = Law(says="what runs out of an open vessel by its weight does so because the vessel is tilted", source=POMARLAN_2023)
LAWS = (
    CONTENTS_MOVE_ALONG, LINKED_MOVE_ALONG, SUPPORTED_MOVE_ALONG, PARTS_MOVE_ALONG, CONTAINMENT_IS_TRANSITIVE, IN_AND_OUT_NEEDS_AN_OPENING,
    FALLING_NEEDS_ABOVE, SUPPORT_PREVENTS_FALLING, A_CHANGE_NEEDS_A_MOVEMENT, HELD_IS_SUPPORTED, COVERED_IS_CLOSED, RUNNING_OUT_NEEDS_TILTING,
)  # fmt: skip


@dataclass(eq=False, kw_only=True)
class ImageSchema(Statement):
    """
    One image schema between certain participants, for as long as it lasts.  The names of the two roles are those of Pomarlan et al.: the locatum is the one that one
    would act on to change it, and the relatum the one it is related to.  Each schema has its own words for them as well.
    """

    source: typing.ClassVar[str]
    """Who describes this schema."""
    means: typing.ClassVar[str]
    """What it is, with ``first`` for the locatum and ``second`` for the relatum.  Models are told so too."""
    has_relatum: typing.ClassVar[bool] = True

    locatum: typing.Any
    """The thing itself, if the caller said what it is, and else its name."""
    relatum: typing.Any = None
    said_by: str | None = None
    follows_from: Law | None = None
    """The law by which it follows from what was said.  None if it was said itself."""
    begins: int = 0
    """The number of the first scene in which it holds, from 0."""
    ends: int | None = None
    """The number of the first scene in which it does not hold any more, or None if it lasts until the end."""
    requires: list[ImageSchema] = field(default_factory=list, repr=False)
    """What has to be so for it to come about."""
    enables: list[ImageSchema] = field(default_factory=list, repr=False)
    """What it helps to bring about.  The same seen from the other side."""
    evidence: list[Evidence] = field(default_factory=list, repr=False)
    named: tuple[str, str | None] = field(default=("", None), repr=False)
    """The names of the two, as the model used them."""

    @property
    def participants(self) -> list[typing.Any]:
        return [each for each in (self.locatum, self.relatum) if each is not None]

    @property
    def conditions(self) -> list[ImageSchema]:
        """Everything that it requires, also by way of others.  The nearest come first."""
        found = list(self.requires)
        for each in found:
            found += [further for further in each.requires if further not in found]
        return found

    def __str__(self) -> str:
        return f"{type(self).__name__}({', '.join(filter(None, self.named))})"


@dataclass(eq=False, kw_only=True)
class Containment(ImageSchema):
    """Something is inside of something else, which has an inside, an outside and a boundary."""

    source: typing.ClassVar[str] = JOHNSON_1987
    means: typing.ClassVar[str] = "the first is inside the second"

    @property
    def contained(self) -> typing.Any:
        return self.locatum

    @property
    def container(self) -> typing.Any:
        return self.relatum


@dataclass(eq=False, kw_only=True)
class Contact(ImageSchema):
    """Two things touch."""

    source: typing.ClassVar[str] = HEDBLOM_2019
    means: typing.ClassVar[str] = "the first touches the second, and is neither supported, held nor pushed by it"


@dataclass(eq=False, kw_only=True)
class Support(Contact):
    """One thing rests on another, which keeps it from falling."""

    source: typing.ClassVar[str] = HEDBLOM_2019
    means: typing.ClassVar[str] = "the first rests on the second, which carries it"

    @property
    def supported(self) -> typing.Any:
        return self.locatum

    @property
    def supporting(self) -> typing.Any:
        return self.relatum


@dataclass(eq=False, kw_only=True)
class Link(Contact):
    """Two things are held together, so that one goes where the other goes, such as a thing in a gripping hand."""

    source: typing.ClassVar[str] = HEDBLOM_2021
    means: typing.ClassVar[str] = "the first is held by the second or fastened to it, such as a cup by a hand"


@dataclass(eq=False, kw_only=True)
class Compulsion(Contact):
    """
    One thing exerts a force on another: it pushes, presses, squeezes, rubs or cuts into it.  Whether that moves the other is said by its movement, and how hard it is is not
    said at all.
    """

    source: typing.ClassVar[str] = JOHNSON_1987
    means: typing.ClassVar[str] = "the first is pushed, pressed, squeezed, rubbed or cut by the second, with force"

    @property
    def pushed(self) -> typing.Any:
        return self.locatum

    @property
    def pushing(self) -> typing.Any:
        return self.relatum


@dataclass(eq=False, kw_only=True)
class PartWhole(ImageSchema):
    """Something is a part of something else.  When it ends, the whole is split, which is SPLITTING, and when it begins, two things are joined."""

    source: typing.ClassVar[str] = JOHNSON_1987
    means: typing.ClassVar[str] = "the first is a part of the second, such as the door of a fridge, or a slice of the loaf until it is cut off"

    @property
    def part(self) -> typing.Any:
        return self.locatum

    @property
    def whole(self) -> typing.Any:
        return self.relatum


@dataclass(eq=False, kw_only=True)
class Above(ImageSchema):
    """One thing is higher than another and over it.  It is what an event needs of VERTICALITY."""

    source: typing.ClassVar[str] = POMARLAN_2023
    means: typing.ClassVar[str] = "the first is over the second without touching it, so that something falling from it would land there"


@dataclass(eq=False, kw_only=True)
class Tilted(ImageSchema):
    """Something is not upright.  Together with :class:`Above` it is what an event needs of VERTICALITY."""

    source: typing.ClassVar[str] = POMARLAN_2023
    means: typing.ClassVar[str] = "the first is tipped over or held at a slant, so that it is not upright as usual; it has no second"
    has_relatum: typing.ClassVar[bool] = False


@dataclass(eq=False, kw_only=True)
class Covering(ImageSchema):
    """Something lies over the whole of a surface or an opening."""

    source: typing.ClassVar[str] = LAKOFF_1987
    means: typing.ClassVar[str] = "the first covers the second, such as a lid a pot, a cloth a table, or butter a slice of bread"

    @property
    def cover(self) -> typing.Any:
        return self.locatum

    @property
    def covered(self) -> typing.Any:
        return self.relatum


@dataclass(eq=False, kw_only=True)
class Opening(ImageSchema):
    """A container can be entered and left.  It is the OPEN of Mandler and the open portal of Pomarlan et al."""

    source: typing.ClassVar[str] = MANDLER_2014
    means: typing.ClassVar[str] = "the first is a container with a free opening; it has no second"
    has_relatum: typing.ClassVar[bool] = False

    @property
    def container(self) -> typing.Any:
        return self.locatum


@dataclass(eq=False, kw_only=True)
class Blockage(ImageSchema):
    """Something stands in the way of something else."""

    source: typing.ClassVar[str] = JOHNSON_1987
    means: typing.ClassVar[str] = "the first cannot go on because the second is in its way"

    @property
    def blocked(self) -> typing.Any:
        return self.locatum

    @property
    def barrier(self) -> typing.Any:
        return self.relatum


@dataclass(eq=False, kw_only=True)
class SourcePathGoal(ImageSchema):
    """
    Something moves from somewhere to somewhere.  GOING_IN, GOING_OUT and falling are merges of this with other schemas in the papers, and one movement can be all three.  So they
    are no classes of their own, but follow from the scenes: :attr:`into`, :attr:`out_of` and :attr:`falls`.
    """

    source: typing.ClassVar[str] = JOHNSON_1987
    means: typing.ClassVar[str] = "the mover goes from a start to a goal"

    start: typing.Any = None
    """What it moves away from, or None."""
    into: list[typing.Any] = field(default_factory=list)
    out_of: list[typing.Any] = field(default_factory=list)
    way: Way = Way.PATH
    falls: bool = False
    """Whether nothing moves it but its weight."""

    def __str__(self) -> str:
        words = [*filter(None, self.named), *([] if self.way is Way.PATH else [str(self.way)])]
        return f"{type(self).__name__}({', '.join(words)})"

    @property
    def mover(self) -> typing.Any:
        return self.locatum

    @property
    def goal(self) -> typing.Any:
        return self.relatum


RELATIONS: dict[str, type[ImageSchema]] = {each.__name__: each for each in (
    Containment, Support, Link, Contact, Compulsion, PartWhole, Above, Tilted, Covering, Opening, Blockage,
)}  # fmt: skip
"""Everything that holds for a while.  Movements are the other sort."""
TOGETHER = (Containment, Contact, Covering)
"""What only begins or ends if something moves."""
HOLDS_UP = (Containment, Support, Link, PartWhole)
"""What keeps something from falling."""
