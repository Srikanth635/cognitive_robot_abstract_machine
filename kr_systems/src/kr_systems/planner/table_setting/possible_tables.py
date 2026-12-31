"""
The goals that can be reached in a world, for a goal that leaves something open.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, partial

from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DiningTable,
    Table,
)
from semantic_digital_twin.world import World

from kr_systems.planner.table_setting.goals import BreakfastTable, SetTable
from kr_systems.planner.table_setting.settings import SettingsFromFrames
from kr_systems.planner.table_setting.table_areas import TableLayout


@dataclass(kw_only=True)
class PossibleTables:
    """
    Every table of a world that has room for a meal, with every number of people that
    fits::

        possible = PossibleTables(world=world, settings=settings)
        a(BreakfastTable)(people=2, table=...).from_(domain=possible.goals).first()
    """

    world: World
    """
    The digital twin.
    """

    settings: SettingsFromFrames
    """
    What the frames say about a table that is set.
    """

    most_people: int = 8
    """
    The largest number of people that is considered.
    """

    meals: tuple[str, ...] = (SetTable.meal,)
    """
    The words for the meals that a table can be set for, apart from those that have a
    class of their own. The frames need not know them yet.
    """

    @cached_property
    def goals(self) -> tuple[SetTable, ...]:
        """
        The goals that fit, those on a table that is meant for meals first.
        """
        return tuple(
            goal
            for table in self._tables()
            for goal_type in (
                *(partial(SetTable, meal=meal) for meal in self.meals),
                BreakfastTable,
            )
            for people in range(1, self.most_people + 1)
            if self._fits(goal=(goal := goal_type(people=people, table=table)))
        )

    def _tables(self) -> list[Table]:
        """
        :return: All tables: dining tables, then tables that are just called tables, and
            then all others, such as coffee tables.
        """
        tables = self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Table
        )
        return sorted(
            tables,
            key=lambda table: (
                not isinstance(table, DiningTable),
                type(table) is not Table,
            ),
        )

    def _fits(self, *, goal: SetTable) -> bool:
        """
        :return: Whether the table of the goal has room for it.
        """
        setting = self.settings.setting_for_meal(meal=goal.meal)
        return TableLayout(goal=goal, setting=setting).has_room()
