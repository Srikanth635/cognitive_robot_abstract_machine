"""
How well a value is backed: the grade of each kind of evidence.
"""

from __future__ import annotations

from enum import StrEnum


# %% the grades
class EvidenceGrade(StrEnum):
    """
    How a value is backed, the best backed first.
    """

    MEASURED = "Measured"
    """
    Measured in a simulation of forces, contact and material behaviour.
    """

    OBSERVED = "Observed"
    """
    Seen in a run: answered by the world, or shown by a trial of the plan.
    """

    DERIVED = "Derived"
    """
    Computed from geometry or from other stored values.
    """

    LEARNED = "Learned"
    """
    Predicted from recorded runs of other cases.
    """

    SOURCED = "Sourced"
    """
    Stated by a source outside the model: a document or a curated example.
    """

    DEFINED = "Defined"
    """
    Follows from the ontology.
    """

    STATED = "Stated"
    """
    Given by the request the action is described for, or stated by the scene.
    """

    CONVENTIONAL = "Conventional"
    """
    Taken by a fixed rule that ignores the case at hand; a starting guess.
    """

    GENERATED = "Generated"
    """
    Stated by a language model; a hypothesis.
    """

    @property
    def rank(self) -> int:
        """
        The position of the grade when values are chosen by it, the best first.
        """
        return list(type(self)).index(self)
