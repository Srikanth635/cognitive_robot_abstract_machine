"""
What of our advice may give way when nothing works with all of it, and in which order.

A **margin** is more than what is needed: 5 cm between a glass and a vase, where one that does not touch is enough.  Margins give way step by
step.  What a margin is there for never gives way: nothing touches what is fragile, nothing is filled further than it has room, and what would
spill is not laid on its side.  Whoever can only go on without that has to fail, and say so.

Which margin gives way first follows from what is said to happen without it: what is spilled can be wiped up, what is broken stays broken.
"""

from __future__ import annotations

from dataclasses import dataclass, field

HARM = ("spillable", "rollable", "tippable", "soakable", "crushable", "wounding", "fragile")
"""The hazards of the property system, the one that is easiest to make good first."""


@dataclass(frozen=True, kw_only=True)
class Margin:
    """A number that may shrink, and never below the last one."""

    name: str
    against: str
    """The hazard it is there for."""
    values: tuple[float, ...]
    """What is kept if possible, and then what is still enough, one after the other."""
    words: str
    """What is said when it was given up, with the number that is left."""
    counts_as: float = 1.0
    """What the number is multiplied by in the words."""

    def said(self, value: float) -> str:
        return self.words.format(value * self.counts_as)


MARGINS = (
    Margin(name="from_above", against="spillable", values=(0.0, 1.0), words="comes from above the vessel, so that what is poured falls further"),
    Margin(name="lip", against="spillable", values=(0.03, 0.03, 0.01), words="holds the lip {:.0f} cm above the rim instead of 3", counts_as=100),
    Margin(name="off_the_middle", against="spillable", values=(0.01, 0.01, 0.005), words="aims only {:.1f} cm inside the edge of the opening instead of 1", counts_as=100),
    Margin(name="upright", against="spillable", values=(1.0, 0.0), words="keeps it upright only as far as reaching the goal allows"),
    Margin(name="loose", against="tippable", values=(0.02, 0.01, 0.004), words="keeps {:.1f} cm away from things that are not fragile instead of 2", counts_as=100),
    Margin(name="distance", against="fragile", values=(0.05, 0.02, 0.005), words="keeps {:.1f} cm away from other things instead of 5", counts_as=100),
    Margin(name="beside", against="fragile", values=(0.01, 0.01, 0.003), words="passes the rim with {:.1f} cm to spare instead of 1", counts_as=100),
)  # fmt: skip

GUARDS = {
    "knock": "something that stands around was knocked",
    "touch": "something fragile was touched, or something fragile touched something else",
    "room": "more was poured than there is room for, or the vessel was touched while pouring",
    "upright": "what can spill was tilted",
    "everything": "none of our advice was kept",
}
"""What never gives way, and what would have to be accepted without it."""


def steps() -> list[dict[str, float]]:
    """The values of all margins, first as they should be, then with ever less, until none is left that may give way."""
    now = {each.name: each.values[0] for each in MARGINS}
    found = [dict(now)]
    for hazard in HARM:
        margins = [each for each in MARGINS if each.against == hazard]
        for at in range(1, max((len(each.values) for each in margins), default=0)):
            now |= {each.name: each.values[at] for each in margins if at < len(each.values)}
            found.append(dict(now))
    return found


@dataclass(kw_only=True, eq=False)
class Leeway:
    """How much of the advice is kept just now.  All transformations of a plan, and the copies of them that try things out, look at the same one."""

    step: int = 0
    without: str | None = None
    """A guard that is left out, only ever while finding out what stands in the way, and never when something is carried out."""
    ladder: list[dict[str, float]] = field(default_factory=steps)
    changed: list[object] = field(default_factory=list)
    """The actions of the latest trial that some advice stands in, which can thus have made it fail."""

    def __deepcopy__(self, memo: dict) -> Leeway:
        return self

    def __getitem__(self, margin: str) -> float:
        return self.ladder[self.step][margin]

    def keeps(self, guard: str) -> bool:
        return self.without not in (guard, "everything")

    def given_up(self, step: int, about: set[str] | None = None) -> list[str]:
        """In words, what is no longer kept at this step."""
        return [
            each.said(self.ladder[step][each.name]) for each in MARGINS
            if self.ladder[step][each.name] != each.values[0] and (about is None or each.name in about)
        ]  # fmt: skip


@dataclass
class Outcome:
    """What became of one step of the plan, for the executor."""

    step: str
    places_tried: int = 0
    of_them_our_own: int = 0
    """Places to stand that the plan had not offered."""
    given_up: list[str] = field(default_factory=list)
    failed_because: str = ""
    """Empty if it went well."""

    def __str__(self) -> str:
        if self.failed_because:
            return f"{self.step}: no way. {self.failed_because}"
        if self.given_up:
            return f"{self.step}: works, but {', and '.join(self.given_up)}."
        return f"{self.step}: works with all advice kept."
