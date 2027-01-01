"""Where the ideas are from, the kinds of participants, and the errors."""

from __future__ import annotations

import enum

from kr_systems import KnowledgeError, NotDescribed

JOHNSON_1987 = "Johnson 1987"
MANDLER_2014 = "Mandler and Pagán Cánovas 2014"
HEDBLOM_2019 = "Hedblom, Kutz, Peñaloza and Guizzardi 2019"
HEDBLOM_2021 = "Hedblom, Pomarlan, Porzel, Malaka and Beetz 2021"
POMARLAN_2023 = "Pomarlan, Dhanabalachandran and Beetz 2023"
LAKOFF_1987 = "Lakoff 1987"
HEDBLOM_2017 = "Hedblom 2017"
DHANABALACHANDRAN_2022 = "Dhanabalachandran, Hedblom and Beetz 2022"
POMARLAN_2024 = "Pomarlan, De Giorgis, Ringe, Hedblom and Tsiogkas 2024"
OURS = "ours"
"""What none of the papers says.  Whatever a language model said has the name of the model instead."""


class ImageSchemaError(KnowledgeError):
    """Something is wrong with what somebody asked or said."""


class NoSuchEvent(ImageSchemaError, NotDescribed):
    """There are no scenes for an event, and the text says why."""


class CannotTakePart(ImageSchemaError):
    """Somebody named a thing for a part that it cannot play, by what the digital twin says that it is."""


class Kind(enum.StrEnum):
    """What sort of participant something is.  It only decides what can move by itself, and what does not move at all."""

    HAND = "hand"
    LIVING = "living being"
    THING = "thing"
    SUBSTANCE = "substance"
    """Something that runs, such as milk or flour."""
    PLACE = "place"
    """Something that stays where it is, such as a table or the floor."""

    @property
    def moves_by_itself(self) -> bool:
        return self in (Kind.HAND, Kind.LIVING)


class Way(enum.StrEnum):
    """How something moves.  They are members of the path family of Hedblom 2017.  CYCLE is what Johnson calls the second."""

    PATH = "along a path"
    LOOP = "over and over"
    """The same movement again and again, such as stirring, wiping or sawing."""
    TURN = "turning"
    """About itself, such as a lid that is screwed or a pancake that is flipped."""
