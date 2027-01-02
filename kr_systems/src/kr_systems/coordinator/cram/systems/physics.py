"""
How the physics system bounds what was decided for an action.

Everything rests on ranges. If the answer is not the same over the whole range, nothing
is asked for, and what is worth measuring is said instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from kr_systems.coordinator import Bound, Ending, Guard, OpenNumber, Source, Step
from kr_systems import Happening, NotKnown
from kr_systems.knowledge_systems.physics.forecasts import (
    CrushForecast,
    Forecast,
    GripForecast,
    LandingForecast,
    PushForecast,
    SpillForecast,
)
from kr_systems.knowledge_systems.physics.digital_twin import HasOpenTop, PhysicsInWorld
from kr_systems.knowledge_systems.physics.things import TraitName
from scipy.constants import g as standard_gravity
from kr_systems.cram_interface.robots import Arm
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import Inertial
from typing_extensions import Any, Iterable, Iterator, Self, Sequence
from kr_systems.world.world_agent import agent_for
from kr_systems.world.world_agent.things import BoxAround

from kr_systems.coordinator.cram.action.describing import required_exactness
from kr_systems.coordinator.cram.action.ways import NumberName, WayName


class PhysicsTopic(StrEnum):
    """
    What is worked out for every step.

    Each can be switched on by itself.
    """

    LANDING = "how hard it lands"
    """
    How fast the thing may touch down, and whether it may fall the last bit.
    """

    NEIGHBOURS = "what would tip beside it"
    """
    What stands around and would tip over rather than slide aside.
    """

    CONTENTS = "whether its contents stay in"
    """
    How fast an open vessel may be moved.
    """

    GRIP = "how firmly to hold it"
    """
    How hard the fingers press, so that it neither slips nor breaks.
    """


class SettingName(StrEnum):
    """
    What is no field of an action, and set on the robot or in its simulation.
    """

    PRESS = "press_of_each_finger"
    """
    How hard each finger may press, in newtons.
    """


class SpeedField(StrEnum):
    """
    The fields of Coraplex for how fast the hand moves with something in it.
    """

    LIFT = "lift_cruise_linear_velocity"
    CARRY = "transport_cruise_linear_velocity"
    LOWER = "placing_cruise_linear_velocity"


@dataclass(eq=False, kw_only=True)
class PhysicsGuard(Guard):
    """
    Asks the physics system.
    """

    name: str = "physics"
    """
    What it is called.
    """

    topics: Sequence[str] = tuple(PhysicsTopic)
    """
    The sorts of questions that it answers in every step.
    """

    system: PhysicsInWorld = field(default_factory=PhysicsInWorld)
    """
    Works everything out.
    """

    landing_margin: float = 1.5
    """
    How many times as fast a landing the thing has to bear.
    """

    contents_margin: float = 2.0
    """
    How many times as much room the liquid has to have as one sudden start needs.

    A stop right after a start can make it rise twice as high. The hand of the simulated
    robot is at full speed within a twentieth of a second, so a gentle start cannot be
    counted on.
    """

    grip_margin: float = 1.5
    """
    How many times as much friction there has to be as is needed to hold the thing.

    In earlier runs in MuJoCo nothing was lost at this margin or above.
    """

    slowest: float = 0.05
    """
    The lowest speed that is asked for, in m/s.

    Something may be so full that no speed is slow enough. Then the hand goes at this
    one, and a warning says so.
    """

    @classmethod
    def keeping_in(
        cls,
        *,
        folder: Path | str | None = None,
        switched_on: Iterable[PhysicsTopic] = (),
    ) -> Self:
        """
        :param folder: Where the estimates of a model for things that nobody has
            measured are kept, in a file of their own.
        :param switched_on: What counts. The rest is only written beside the decisions.
        :return: The guard for a coordinator.
        """
        file = None if folder is None else Path(folder) / "physics.json"
        return cls(
            system=PhysicsInWorld(learned_path=file),
            switched_on=frozenset(switched_on),
        )

    def bounds(self, *, topic: str, step: Step) -> list[Bound]:
        match topic:
            case PhysicsTopic.LANDING:
                return [*self._landing(step=step)]
            case PhysicsTopic.NEIGHBOURS:
                return [*self._neighbours(step=step)]
            case PhysicsTopic.GRIP:
                return [*self._grip(step=step)]
            case _:
                return [*self._contents(step=step)]

    def concerned_by(self, *, topic: str, step: Step) -> Sequence[str]:
        names = {
            PhysicsTopic.LANDING: (SpeedField.LOWER, WayName.LET_GO_ONLY_ON_CONTACT),
            PhysicsTopic.NEIGHBOURS: (
                WayName.KEEP_AWAY_FROM_OTHERS,
                NumberName.DISTANCE_TO_KEEP,
            ),
            PhysicsTopic.CONTENTS: (SpeedField.LIFT, SpeedField.CARRY),
            PhysicsTopic.GRIP: (SettingName.PRESS,),
        }[PhysicsTopic(topic)]
        possible = {*step.field_names}
        if Happening.TAKEN in step.given.happens:
            possible.add(SettingName.PRESS)
        return [each for each in names if each in possible]

    def learn(self, *, step: Step, ending: Ending, source: Source) -> list[str]:
        """
        As :meth:`Guard.learn`. What was measured counts for this very thing from now on.
        """
        learned = []
        for each in ending.measured:
            self.system.observe(
                thing=step.given.thing,
                trait_name=each.property_name,
                observed=each.value,
                source=source.name,
                is_simulation=source.is_simulation,
                rests_on=source.rests_on,
            )
            name = TraitName.from_name(name=each.property_name)
            learned.append(f"that the {name.value} of {each.thing} is {each.value:.3g}")
        return learned

    # %% how hard it lands

    def _landing(self, *, step: Step) -> Iterator[Bound]:
        """
        :return: How fast the hand may lower the thing, and whether it has to stand
            before the hand opens.
        """
        thing = step.given.thing
        for number in self._speeds(step=step, names=(SpeedField.LOWER,)):
            forecast = self._forecast(
                forecast_type=LandingForecast, thing=thing, setting=number.usual
            )
            yield self._speed_bound(
                topic=PhysicsTopic.LANDING,
                number=number,
                forecast=forecast,
                margin=self.landing_margin,
            )
            yield from self._bounds_for_the_fall(step=step, forecast=forecast)

    def _bounds_for_the_fall(
        self, *, step: Step, forecast: LandingForecast
    ) -> Iterator[Bound]:
        """
        The hand can be as far too high as the action is inexact.

        :return: That it has to wait for the contact, if the thing does not bear to fall
            that far.
        """
        if WayName.LET_GO_ONLY_ON_CONTACT not in {each.name for each in step.ways}:
            return
        speed = forecast.careful_setting(wanted_margin=self.landing_margin)
        if isinstance(speed, NotKnown):
            return
        fall = speed**2 / (2 * standard_gravity)
        possible = required_exactness(step.given.action)
        if fall >= possible:
            return
        yield Bound(
            guard=self,
            topic=PhysicsTopic.LANDING,
            about=WayName.LET_GO_ONLY_ON_CONTACT,
            words=f"{forecast.thing.thing_name} may only fall {1000 * fall:.2g} mm, and "
            f"the hand can be {1000 * possible:.2g} mm too high when it opens",
            original=forecast,
            is_needed=True,
            worth_measuring=self._worth_measuring(forecast=forecast),
        )

    # %% what is beside it

    def _neighbours(self, *, step: Step) -> Iterator[Bound]:
        """
        A push at the top is the one that tips something most easily, and whatever goes
        down beside it passes there.

        :return: That a distance has to be kept, for everything around that would tip.
        """
        given = step.given
        is_in_the_hand = given.happens & {Happening.TAKEN, Happening.HELD}
        if not is_in_the_hand or not self._can_keep_away(step=step):
            return
        for neighbour in dict.fromkeys((*given.around, *given.beside_the_places)):
            height = self._height_of_the_push(step=step, neighbour=neighbour)
            if height is None:
                continue
            forecast = self._forecast(
                forecast_type=PushForecast, thing=neighbour, setting=height
            )
            tips = forecast.goes_well is False
            yield from self._distance_bounds(
                step=step, forecast=forecast, is_needed=tips
            )

    @staticmethod
    def _can_keep_away(*, step: Step) -> bool:
        """
        :return: Whether a distance to others can be kept in the action at all.
        """
        return WayName.KEEP_AWAY_FROM_OTHERS in {each.name for each in step.ways}

    @staticmethod
    def _height_of_the_push(*, step: Step, neighbour: HasRootBody) -> float | None:
        """
        :return: How high above its own foot something can be touched, in metres; none
            if the hand stays above it.
        """
        around = _height_range(thing=neighbour)
        if around is None:
            return None
        foot, top = around
        held = _height_range(thing=step.given.thing)
        comes_from_above = held is not None and top <= held[0]
        if Happening.TAKEN in step.given.happens and comes_from_above:
            return None
        return top - foot if top > foot else None

    def _distance_bounds(
        self, *, step: Step, forecast: PushForecast, is_needed: bool
    ) -> Iterator[Bound]:
        """
        How much of the distance there is room for is found out by whoever keeps it.

        :param is_needed: Whether the thing tips in any case.
        :return: What that means for the way of keeping away and for its distance.
        """
        name = forecast.thing.thing_name
        height = f"when it is touched {forecast.setting:.2g} m above its foot"
        words = f"{name} tips over {height}"
        if not is_needed:
            slides = forecast.goes_well is True
            words = f"{name} {'slides aside' if slides else 'may tip over'} {height}"
        about = {
            "guard": self,
            "topic": PhysicsTopic.NEIGHBOURS,
            "original": forecast,
            "words": words,
            "worth_measuring": self._worth_measuring(forecast=forecast),
        }
        yield Bound(about=WayName.KEEP_AWAY_FROM_OTHERS, is_needed=is_needed, **about)
        for number in step.numbers:
            if is_needed and number.name == NumberName.DISTANCE_TO_KEEP:
                yield Bound(about=number.name, least=number.usual, **about)

    # %% what is in it

    def _contents(self, *, step: Step) -> Iterator[Bound]:
        """
        :return: How fast the hand may lift and carry the thing. Nothing, if it is not
            known to be open.
        """
        thing = step.given.thing
        if not HasOpenTop(thing=thing)():
            return
        for number in self._speeds(
            step=step, names=(SpeedField.LIFT, SpeedField.CARRY)
        ):
            yield self._speed_bound(
                topic=PhysicsTopic.CONTENTS,
                number=number,
                forecast=self._forecast(
                    forecast_type=SpillForecast, thing=thing, setting=number.usual
                ),
                margin=self.contents_margin,
            )

    # %% how firmly it is held

    def _grip(self, *, step: Step) -> Iterator[Bound]:
        """
        No more than is needed is pressed, since that is what does least harm.

        The motor also has to carry the fingers, which matters for something as light as
        an egg. If the thing may not bear that, a press in the middle is as far from
        slipping as from breaking.

        :return: How hard each finger presses.
        """
        happens = step.given.happens
        if Happening.TAKEN not in happens:
            return
        if Happening.LIFTED not in happens:
            yield self._hold_on_a_handle(step=step)
            return
        about = {"thing": step.given.thing, "setting": 1.0}
        grip = self._forecast(forecast_type=GripForecast, **about)
        crush = self._forecast(forecast_type=CrushForecast, **about)
        name = grip.thing.thing_name
        needed = grip.careful_setting(wanted_margin=self.grip_margin)
        if not isinstance(needed, NotKnown):
            needed += self._weight_of_a_finger(arm=step.given.arm)
        borne = crush.careful_setting(wanted_margin=1.0)
        common = {
            "guard": self,
            "topic": PhysicsTopic.GRIP,
            "about": SettingName.PRESS,
            "original": grip,
        }
        measuring = self._worth_measuring(forecast=grip)
        both = tuple(
            dict.fromkeys((*measuring, *self._worth_measuring(forecast=crush)))
        )
        if isinstance(needed, NotKnown):
            words = f"nobody knows how firmly {name} has to be held"
            yield Bound(words=words, worth_measuring=measuring, **common)
            return
        words = f"each finger presses {name} with {{:.2g}} N"
        if isinstance(borne, NotKnown):
            yield Bound(
                words=words.format(needed),
                sets=needed,
                warning="nobody knows whether it bears that",
                worth_measuring=both,
                **common,
            )
            return
        if needed <= borne:
            yield Bound(
                words=f"{words.format(needed)}, and it bears {borne:.2g} N",
                sets=needed,
                worth_measuring=measuring,
                **common,
            )
            return
        common["original"] = crush
        least = grip.favourable_setting(wanted_margin=1.0)
        most = crush.favourable_setting(wanted_margin=1.0)
        if least > most:
            yield Bound(
                words=f"{name} slips below {least:.2g} N and breaks above {most:.2g} N, "
                "so no press of two fingers holds it safely",
                forbids=True,
                worth_measuring=both,
                **common,
            )
            return
        middle = math.sqrt(needed * borne)
        yield Bound(
            words=words.format(middle),
            sets=middle,
            warning=f"to be sure that it does not slip takes {needed:.2g} N, and it "
            f"surely bears only {borne:.2g} N",
            worth_measuring=both,
            **common,
        )

    def _hold_on_a_handle(self, *, step: Step) -> Bound:
        """
        What stays attached is not carried, so its weight says nothing of how hard it
        has to be held. That depends on how hard the door or the drawer moves.

        :return: That the usual press stays, and why.
        """
        crush = self._forecast(
            forecast_type=CrushForecast, thing=step.given.thing, setting=1.0
        )
        return Bound(
            guard=self,
            topic=PhysicsTopic.GRIP,
            about=SettingName.PRESS,
            original=crush,
            words=f"nobody knows how hard what {crush.thing.thing_name} belongs to moves, "
            "and so not how firmly it has to be held",
        )

    @staticmethod
    def _weight_of_a_finger(*, arm: Arm) -> float:
        """
        In some postures of the hand its own weight pulls a finger away from the thing.

        :return: How much of the press that can take at most, in newtons.
        """
        fingers = getattr(arm.end_effector, "fingers", ())
        # The digital twin gives every body a mass of which nobody said anything.
        unknown = Inertial().mass
        masses = [
            sum(
                body.inertial.mass
                for body in finger.bodies
                if body.inertial is not None and body.inertial.mass != unknown
            )
            for finger in fingers
        ]
        return max(masses, default=0.0) * standard_gravity

    # %% what they share

    @staticmethod
    def _speeds(*, step: Step, names: Sequence[str]) -> list[OpenNumber]:
        """
        :return: The numbers of the step that have one of the names.
        """
        return [each for each in step.numbers if each.name in names]

    def _forecast(
        self, *, forecast_type: type[Forecast], thing: HasRootBody, setting: float
    ) -> Any:
        """
        :return: What the physics system says about a thing at a setting.
        """
        return self.system.forecast(
            forecast_type=forecast_type, thing=thing, setting=setting
        )

    def _speed_bound(
        self,
        *,
        topic: PhysicsTopic,
        number: OpenNumber,
        forecast: Forecast,
        margin: float,
    ) -> Bound:
        """
        :param margin: How many times as much there has to be as is needed.
        :return: The highest speed, or only what is worth measuring if there is none.
        """
        about = {
            "guard": self,
            "topic": topic,
            "about": number.name,
            "original": forecast,
            "worth_measuring": self._worth_measuring(forecast=forecast),
        }
        name = forecast.thing.thing_name
        most = forecast.careful_setting(wanted_margin=margin)
        if isinstance(most, NotKnown):
            return Bound(
                words=f"nobody knows how fast {name} may go ({topic})", **about
            )
        if most >= self.slowest:
            shown = "any speed" if math.isinf(most) else f"at most {most:.2g} m/s"
            return Bound(words=f"{shown} for {name} ({topic})", most=most, **about)
        return Bound(
            words=f"at most {self.slowest:.2g} m/s for {name} ({topic})",
            most=self.slowest,
            warning=f"only {most:.2g} m/s would be sure to do no harm, which is too slow "
            "to go",
            **about,
        )

    @staticmethod
    def _worth_measuring(*, forecast: Forecast) -> tuple[str, ...]:
        """
        :return: What it rests on and nobody knows, and then what is not known exactly,
            the least certain first.
        """
        uncertain = (str(each.trait_name) for each in forecast.uncertain_traits)
        return (*map(str, forecast.missing_traits), *uncertain)


def _height_range(*, thing: HasRootBody) -> tuple[float, float] | None:
    """
    :return: How high the foot and the top of something upright are above the origin of
        the world, in metres; none if it has no shape.
    """
    box = agent_for(thing.root._world).ask(BoxAround(thing=thing), asked_by="physics")
    if isinstance(box.holds, NotKnown):
        return None
    height = float(thing.root.global_transform.to_np()[2, 3])
    return height + float(box.holds.low[2]), height + float(box.holds.high[2])
