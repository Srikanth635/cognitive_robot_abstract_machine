"""
Why a model's answer is refused: a value the model is shown, as data, when it is asked
again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from typing_extensions import Any


# %% the base
@dataclass(frozen=True, kw_only=True)
class Rejection:
    """
    Why an answer was refused.

    A rejection is returned, never raised: a model answering wrongly is expected, and
    asking again may fix it.
    """

    def details(self) -> dict[str, Any]:
        """
        :return: What the rejection found, as the data a repair shows the model.
        """
        return asdict(self)
