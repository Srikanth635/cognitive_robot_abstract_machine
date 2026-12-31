"""
Answers that somebody wrote down in place of a language model.
"""

from __future__ import annotations

from typing_extensions import Any


def answer(**changed: Any) -> dict[str, Any]:
    """
    :return: What a model would say of a glass, apart from what is changed.
    """
    spans = {
        "friction_in_hand": (0.5, 1.0),
        "friction_on_surface": (0.2, 0.5),
        "empty_mass": (0.2, 0.3),
        "full_mass": (0.4, 0.6),
        "base_radius": (0.03, 0.04),
        "inner_radius": (0.03, 0.04),
        "inner_height": (0.1, 0.12),
        "bearable_press": (40.0, 100.0),
        "bearable_landing_speed": (0.5, 1.0),
    } | changed
    traits = {
        name: span and {"low": span[0], "high": span[1]} for name, span in spans.items()
    }
    return {"found": "thing", **traits}


ANSWERS = {
    "traits of glass": answer(),
    "traits of cracker": answer(
        empty_mass=(0.3, 0.4),
        full_mass=(0.3, 0.4),
        bearable_press=(1.0, 2.0),
        inner_radius=None,
        inner_height=None,
    ),
    "traits of hammer": answer(
        inner_radius=None,
        inner_height=None,
        bearable_press=None,
        bearable_landing_speed=None,
    ),
}
