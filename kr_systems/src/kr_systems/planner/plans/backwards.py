"""
Works backwards from what is needed: if it is not so, it looks for an action that brings
it about, and then sees to what that action needs.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import permutations

from krrood.planning.state import State
from krrood.symbol_graph.symbol_graph import Symbol

from kr_systems.planner.plans.frame_actions import FrameAction
from kr_systems.planner.goals.needs import (
    IsHeld,
    IsInState,
    IsOn,
    Need,
    PartIsOpen,
    PartIsShut,
)
from kr_systems.planner.plans.repertoire import Repertoire


@dataclass(kw_only=True, eq=False)
class FoundStep(Symbol):
    """
    An action that was found, and what it is good for.
    """

    action: FrameAction
    """
    What is done.
    """

    provides: Need
    """
    What is so afterwards, and was not before.
    """

    needed_by: FrameAction | None
    """
    The action that needs it.

    None if it is the goal itself.
    """


@dataclass(frozen=True, kw_only=True)
class Way:
    """
    Steps that lead to something, and what is so after them.
    """

    steps: tuple[FoundStep, ...]
    """
    What is done, in this order.
    """

    state: State
    """
    What is expected of the world afterwards.
    """


@dataclass(kw_only=True)
class BackwardSearch:
    """
    Finds the shortest way to what is needed.
    """

    repertoire: Repertoire
    """
    Knows what can be done about something.
    """

    most_steps: int = 6
    """
    How long a way may be.
    """

    cannot_be_met: list[Need] = field(default_factory=list, init=False)
    """
    What is not so and what no action brings about, as the last search found.
    """

    _met: dict[tuple[int, type[Need], str], bool] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found to be so in each state, since the same is asked again and again.
    """

    _providers: dict[tuple[int, type[Need], str], list[FrameAction]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was found to bring something about in each state.
    """

    _states: dict[int, State] = field(default_factory=dict, init=False, repr=False)
    """
    The states that were asked about, so that each keeps its number.
    """

    def way_to(self, *, needs: tuple[Need, ...], state: State) -> Way | None:
        """
        :param needs: What has to be so at the same time in the end.
        :param state: What is expected of the world.
        :return: The shortest way, or None if there is none.
        """
        self.cannot_be_met = []
        for most in range(self.most_steps + 1):
            ways = self._ways_to_all(needs=needs, state=state, most=most, above=())
            if (way := next(ways, None)) is not None:
                return way
        return None

    def _ways(
        self, *, need: Need, state: State, most: int, above: tuple[FrameAction, ...]
    ) -> Iterator[Way]:
        """
        :param most: How many steps there may be.
        :param above: The actions that this is needed for, the last one directly.

            None of them is used once more on the way, since that would lead in a circle.
        :return: The ways to one thing that is needed.
        """
        if self._is_met(need=need, state=state):
            yield Way(steps=(), state=state)
            return
        providers = self._that_provide(need=need, state=state)
        if not providers:
            self._note(need=need)
        if most == 0:
            return
        for action in providers:
            if any(action is each for each in above):
                continue
            for before in self._ways_to_all(
                needs=action.needs(), state=state, most=most - 1, above=(*above, action)
            ):
                step = FoundStep(
                    action=action,
                    provides=need,
                    needed_by=above[-1] if above else None,
                )
                yield Way(
                    steps=(*before.steps, step),
                    state=before.state.apply_action(action=action),
                )

    def _ways_to_all(
        self,
        *,
        needs: tuple[Need, ...],
        state: State,
        most: int,
        above: tuple[FrameAction, ...],
    ) -> Iterator[Way]:
        """
        Seeing to one need can undo another, such as when a hand is freed for it. So
        what is so already is seen to as well, and they are tried in every order.

        :return: The ways after which all that is needed is so at the same time.
        """
        for order in permutations(needs):
            for way in self._one_after_the_other(
                needs=order, state=state, most=most, above=above
            ):
                if all(self._is_met(need=each, state=way.state) for each in needs):
                    yield way

    def _one_after_the_other(
        self,
        *,
        needs: tuple[Need, ...],
        state: State,
        most: int,
        above: tuple[FrameAction, ...],
    ) -> Iterator[Way]:
        """
        :return: The ways that see to some needs in the order given.
        """
        if not needs:
            yield Way(steps=(), state=state)
            return
        first, *others = needs
        for way in self._ways(need=first, state=state, most=most, above=above):
            for rest in self._one_after_the_other(
                needs=tuple(others),
                state=way.state,
                most=most - len(way.steps),
                above=above,
            ):
                yield Way(steps=(*way.steps, *rest.steps), state=rest.state)

    def _key(self, *, need: Need, state: State) -> tuple[int, type[Need], str]:
        """
        :return: What tells a need in a state from others.
        """
        self._states[id(state)] = state
        return id(state), type(need), str(need)

    def _is_met(self, *, need: Need, state: State) -> bool:
        """
        :return: Whether something is so in a state.
        """
        key = self._key(need=need, state=state)
        if key not in self._met:
            self._met[key] = need.is_met(state=state)
        return self._met[key]

    def _that_provide(self, *, need: Need, state: State) -> list[FrameAction]:
        """
        :return: The actions after which something is so.
        """
        key = self._key(need=need, state=state)
        if key not in self._providers:
            self._providers[key] = [
                action
                for action in self.repertoire.bringing_about(need=need, state=state)
                if self._provides(action=action, need=need, state=state)
            ]
        return self._providers[key]

    @staticmethod
    def _provides(*, action: FrameAction, need: Need, state: State) -> bool:
        """
        :return: Whether something would be so after an action, if that could be done.
        """
        about = need.about
        if isinstance(need, (IsHeld, IsOn, PartIsOpen, PartIsShut, IsInState)):
            return any(
                each.slot == about.slot
                and each.owner is about.owner
                and each.value == about.value
                for each in action.results
            )
        after = state.apply_effects(*action.effects())
        return need.is_met(state=after)

    def _note(self, *, need: Need) -> None:
        """
        Keep what nothing brings about, once, and what would be missing for an action
        that could.
        """
        for each in self.repertoire.lacking.values():
            if str(each) not in {str(known) for known in self.cannot_be_met}:
                self.cannot_be_met.append(each)
        if str(need) not in {str(each) for each in self.cannot_be_met}:
            self.cannot_be_met.append(need)
