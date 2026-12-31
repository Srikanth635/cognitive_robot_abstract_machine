"""
What this is for.  A language model knows about everything, and a robot in a kitchen needs little of that.  So every
question says where the robot works, and whoever is asked to describe something can say that it has no place there.
"""

from __future__ import annotations

import typing

SCOPE = (
    "The robot works in a private household, above all in its kitchen. It handles food, dishes, tools and furniture, "
    "and helps with everyday work: fetching and putting away, preparing and serving food and drink, setting and "
    "clearing tables, tidying, cleaning and laundry. Say only what matters for that. Leave out social life, travel, "
    "professions and industry."
)

CONFIDENCES = (0.0, 0.2, 0.4, 0.6, 0.8, 0.95)
"""The only ones there are, since nobody can tell 0.7 from 0.75, and least of all twice in the same way."""

CONVENTIONS = (
    "Say what most households would agree on, and not a rare case. If several answers are equally good, take the "
    "simplest one, or of listed options the first.",
    "Use a known class, slot, action, purpose or unit wherever it means the same. Give something a new name only if "
    "nothing known does.",
    "A new name is the everyday word for it: singular, without a brand, a colour or a size. A slot that is true or "
    "false is named by the property itself, so open, and neither is_open nor closed.",
    "Confidences are shares of 100 ordinary cases: 0.95 for nearly all, 0.8 for most, 0.6 for more than half, 0.4 for "
    "one of a few usual cases, 0.2 for a guess, 0 for never. Use only these.",
    "Where an answer can be null, null says that there is nothing to say. An empty list says that there is none.",
    "Round numbers to two digits, such as 85 or 0.25, and give them in the unit that is asked for.",
)
"""
What keeps two answers to the same question alike.  Where there is no single right answer, it says which one to give.
"""

OUTSIDE = "outside_household"
"""The property of an answer that says so."""


def with_way_out(schema: dict[str, typing.Any]) -> dict[str, typing.Any]:
    """The form of an answer that may also be that there is nothing to describe."""
    note = (
        "Leave this out if it can be found or done in a private household. If not, say why in a few words, and fill in "
        "the rest as briefly as you can. It is not used then."
    )
    properties = {**schema["properties"], OUTSIDE: {"type": "string", "description": note}}
    return {**schema, "properties": properties}
