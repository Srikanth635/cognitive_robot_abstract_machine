"""
The planner: the steps a robot carries out in one home for a task given in words,
drafted before any of their actions is resolved.

Every part of a plan is written by a language model and checked before the next is asked
for. The home is asked only through :class:`llm_reasoner.planner.home_to_check.HomeToCheck`.
"""

from __future__ import annotations
