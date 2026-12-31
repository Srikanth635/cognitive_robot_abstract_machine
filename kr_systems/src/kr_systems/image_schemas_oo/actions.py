"""
How an action is asked about that has a name in the other systems or in CRAM.  ``actions.json`` has those that the systems share, so that their participants are called the same
everywhere.  Any other action of CRAM can be asked for by its class, and then its own description is the question.  Which scenes an action has is always what a model said.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class NamedAction:
    """An action that is asked for by its name, with roles in the place of things."""

    name: str
    asked_as: str
    also_called: str = ""
    """As CRAM calls it."""
    roles: tuple[str, ...] = ()
    """What takes part.  The model says it if this is empty."""


ACTIONS = tuple(NamedAction(**each | {"roles": tuple(each["roles"])}) for each in json.loads(Path(__file__).with_name("actions.json").read_text(encoding="utf-8")))


def action_called(event: str | type) -> NamedAction | None:
    """
    :param event: a name, or the class of an action, such as ``CuttingAction`` of Coraplex.
    :return: None if it is neither a class nor one of :data:`ACTIONS`.
    """
    name = event if isinstance(event, str) else event.__name__
    known = next((each for each in ACTIONS if _plain(name) in (_plain(each.name), _plain(each.also_called))), None)
    if known is not None or isinstance(event, str):
        return known
    return NamedAction(name=name.lower(), also_called=name, asked_as=" ".join(f"{name}: {inspect.getdoc(event) or ''}".split()))


def _plain(name: str) -> str:
    return "".join(each for each in name.lower() if each.isalnum())
