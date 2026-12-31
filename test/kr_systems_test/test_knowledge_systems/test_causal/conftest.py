import copy

import pytest

from kr_systems.knowledge_systems.causal import CausalSystem, Prepared


def variable(name, role, values, usual, about="none", wanted=()):
    return {"name": name, "about": about, "role": role, "values": values.split(), "usual": usual, "wanted": list(wanted)}


def when(then, **conditions):
    return {"when": [{"variable": name.replace("_", " "), "is": some.split()} for name, some in conditions.items()], "then": then}


WATERING = {
    "found": "causes and effects",
    "participants": ["can", "pot"],
    "variables": [
        variable("tilt speed", "chosen", "slow medium fast", "medium", "can"),
        variable("pot moved closer", "chosen", "no yes", "no", "pot"),
        variable("fill level", "given", "low half full", "half", "can"),
        variable("pot size", "given", "small large", "large", "pot"),
        variable("flow", "follows", "gentle strong", "gentle", "can"),
        variable("spilled", "follows", "nothing little much", "nothing", wanted=["nothing"]),
    ],
    "mechanisms": [
        {"effect": "flow", "how": "A steeper surface drives the water out faster.", "rules": [when("strong", tilt_speed="fast"), when("strong", fill_level="full", tilt_speed="medium")], "otherwise": "gentle"},
        {
            "effect": "spilled",
            "how": "A strong jet overshoots the rim.",
            "rules": [when("much", flow="strong", pot_size="small"), when("little", flow="strong", pot_moved_closer="no")],
            "otherwise": "nothing",
        },
    ],
}  # fmt: skip


@pytest.fixture
def answer():
    """What a model could have said, written by hand."""
    return copy.deepcopy(WATERING)


@pytest.fixture
def watering(answer):
    system = CausalSystem()
    with system.asking(Prepared(answers={"water a plant": answer})):
        return system.model_of("water a plant")
