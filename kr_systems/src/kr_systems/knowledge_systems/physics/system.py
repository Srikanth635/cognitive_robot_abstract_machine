"""
Where everything is asked for.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path

from kr_systems import Claim, GoesByBasicFacts, InUse, KnowledgeSystem, Learned
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any, Hashable, Iterator, Mapping, TypeVar

from kr_systems.knowledge_systems.physics.exceptions import ThingNotRecognized
from kr_systems.knowledge_systems.physics.forecasts import Forecast
from kr_systems.knowledge_systems.physics.questions import AnswerField, EstimateTraits, Found
from kr_systems.knowledge_systems.physics.telling import claims_of, traits_told
from kr_systems.knowledge_systems.physics.things import Origin, PhysicalThing, Trait, TraitName
from semantic_digital_twin.semantic_annotations.qualities.quality import Quality

AnyForecast = TypeVar("AnyForecast", bound=Forecast)

# %% what is kept


class KnowledgeFile(PathEnumeration):
    """
    The files that come with this package.
    """

    LIBRARY = Path(__file__).with_name("library.json")
    """
    What models have estimated so far, unchanged.

    It only saves asking for it again.
    """


class KeptSort(StrEnum):
    """
    The sorts of entries in the file of what was learned.
    """

    ESTIMATES = "estimates"
    """
    What a model said of a sort of thing.
    """

    OBSERVATIONS = "observations"
    """
    What was seen of a trait of a sort of thing.
    """


class ObservationField(StrEnum):
    """
    The fields of one kept observation.
    """

    SORT = "sort"
    TRAIT_NAME = "trait"
    OBSERVED = "observed"
    SOURCE = "source"


# %% what a thing is


@dataclass(frozen=True, kw_only=True)
class Description:
    """
    What is known of a thing before anybody is asked.
    """

    thing_name: str
    """
    What it is called.
    """

    sort: str
    """
    The words by which a model is asked about such things.
    """

    measured_traits: Mapping[TraitName, Trait] = field(default_factory=dict)
    """
    What the world says of it.
    """


# %% the system


@dataclass(eq=False, kw_only=True)
class PhysicsSystem(KnowledgeSystem, GoesByBasicFacts):
    """
    Says what will happen to a thing, and which press or speed is enough::

        physics = PhysicsSystem()
        grip = physics.forecast(
            forecast_type=GripForecast, thing="drinking glass", setting=12.0
        )
        grip.goes_well                              # True, False or not known
        grip.careful_setting(wanted_margin=1.5)     # the press that is enough

    The outcome is always worked out. A language model only estimates traits that
    nobody has measured, and only inside of :meth:`~KnowledgeSystem.asking`.
    """

    learned_path: Path | None = None
    """
    A file for estimates and observations.

    Without one, they are forgotten with this object.
    """

    library_path: Path | None = KnowledgeFile.LIBRARY.value
    """
    Estimates from before, which count until there are others.
    """

    contract: EstimateTraits = field(default_factory=EstimateTraits)
    """
    How a model is asked.
    """

    things: dict[str, PhysicalThing] = field(default_factory=dict, init=False)
    """
    Everything that was asked about, as it was known last, by its name.
    """

    _forecasts: dict[Hashable, Forecast] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    Everything that was forecast, by what it is about.
    """

    _observed_traits: dict[str, dict[TraitName, Trait]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was seen on single things, by their names.
    """

    _learned: Learned = field(init=False, repr=False)
    """
    What :attr:`learned_path` holds.
    """

    _library: Learned = field(init=False, repr=False)
    """
    What :attr:`library_path` holds.
    """

    in_use = InUse(lambda: PhysicsSystem())

    def __post_init__(self) -> None:
        """
        Reads both files.
        """
        self._learned = Learned(self.learned_path, sorts=tuple(KeptSort))
        self._library = Learned(self.library_path, sorts=tuple(KeptSort))

    # %% what is asked

    def describe(self, *, thing: Any) -> Description:
        """
        :param thing: What somebody asks about: here, the name of a sort of thing.
        :return: What is known of it before anybody is asked.
        :raises ThingNotRecognized: If it is nothing that this system can read.
        """
        if not isinstance(thing, str):
            raise ThingNotRecognized(given_type=type(thing))
        return Description(thing_name=thing, sort=thing)

    def look_up(self, *, thing: Any) -> PhysicalThing:
        """
        :param thing: Whatever :meth:`describe` takes, or something from here.
        :return: All that is known of it now. What the world says counts most, then what
            was seen on this very thing, then the estimate for its sort.
        """
        if isinstance(thing, PhysicalThing):
            return thing
        described = self.describe(thing=thing)
        found = replace(
            self._estimate(sort=described.sort),
            thing_name=described.thing_name,
            sort=described.sort,
            **self._observed_traits.get(described.thing_name, {}),
        )
        found = replace(found, **described.measured_traits)
        known = self.things.get(described.thing_name)
        if known is not None and known.is_same(other=found):
            return known
        self.things[described.thing_name] = found
        return found

    def forecast(
        self,
        *,
        forecast_type: type[AnyForecast],
        thing: Any,
        setting: float,
        **conditions: float,
    ) -> AnyForecast:
        """
        :param forecast_type: What is to be found out, such as :class:`GripForecast`.
        :param thing: Whatever :meth:`look_up` takes.
        :param setting: The press, speed or height that it is about.
        :param conditions: Further fields of that forecast.
        :return: The forecast. The same question about the same thing gets the same
            object, with its evidence.
        """
        known = self.look_up(thing=thing)
        key = forecast_type, id(known), setting, tuple(sorted(conditions.items()))
        if key not in self._forecasts:
            self._forecasts[key] = forecast_type(
                thing=known, setting=setting, **conditions
            )
        return self._forecasts[key]

    # %% what is seen

    def observe(
        self, *, thing: Any, trait_name: TraitName, observed: float, source: str
    ) -> None:
        """
        Takes in what was measured on a thing. From now on that is what the thing has,
        and the range for its sort gets wide enough for it.

        :param thing: Whatever :meth:`describe` takes.
        :param trait_name: What was measured.
        :param observed: How much it is, in the units of the SI.
        :param source: Who or what measured it.
        """
        described = self.describe(thing=thing)
        if described.thing_name != described.sort:
            seen = self._observed_traits.setdefault(described.thing_name, {})
            seen[trait_name] = Trait.from_measurement(
                trait_name=trait_name, measured=observed, origin=Origin.OBSERVED
            )
        self._learned.note(
            KeptSort.OBSERVATIONS,
            f"{len(self._learned[KeptSort.OBSERVATIONS]) + 1}",
            {
                ObservationField.SORT: described.sort,
                ObservationField.TRAIT_NAME: trait_name,
                ObservationField.OBSERVED: observed,
                ObservationField.SOURCE: source,
            },
            None,
        )

    # %% what others can know from here

    def basic_facts(self) -> list[Claim]:
        """
        :return: Size and weight of every sort that was estimated, and of every single
            thing that was measured. Nobody is asked for more.
        """
        sorts = {
            *self._learned[KeptSort.ESTIMATES],
            *self._library[KeptSort.ESTIMATES],
        }
        known = [self._own_estimate(sort=each) for each in sorted(sorts)]
        single = [each for each in self.things.values() if each.thing_name != each.sort]
        measured = (claim for each in single for claim in claims_of(each))
        return [claim for each in known for claim in claims_of(each)] + [
            claim for claim in measured if claim.thing is not None
        ]

    # %% what is known of a sort

    def _estimate(self, *, sort: str) -> PhysicalThing:
        """
        :return: What a model estimated for a sort of thing, widened by what was seen.
            Without any estimate, nothing is known of it.
        """
        told = traits_told(self.told_by_others(sort))
        if self._entry(sort=sort) is None and self._asking is not None:
            self._ask(sort=sort, known=told)
        own = self._own_estimate(sort=sort)
        better = {
            name: trait
            for name, trait in told.items()
            if not isinstance(getattr(own, name), Trait)
            or (trait.said_by is None and getattr(own, name).said_by is not None)
        }
        mass = better.get(TraitName.EMPTY_MASS)
        if mass is not None and self._is_never_emptied(thing=own):
            better[TraitName.FULL_MASS] = replace(mass, trait_name=TraitName.FULL_MASS)
        return self._not_lighter_when_full(thing=replace(own, **better))

    @staticmethod
    def _is_never_emptied(*, thing: PhysicalThing) -> bool:
        """
        :return: Whether it was said to weigh the same with and without contents.
        """
        empty, full = thing.empty_mass, thing.full_mass
        return (
            isinstance(empty, Trait)
            and isinstance(full, Trait)
            and empty.value == full.value
        )

    @staticmethod
    def _not_lighter_when_full(*, thing: PhysicalThing) -> PhysicalThing:
        """
        :return: The thing with the mass when full as large as that when empty, if two
            sources say otherwise.
        """
        empty, full = thing.empty_mass, thing.full_mass
        if not (isinstance(empty, Trait) and isinstance(full, Trait)):
            return thing
        value = Quality.closed_range(
            lower=max(empty.value.lower, full.value.lower),
            upper=max(empty.value.upper, full.value.upper),
        )
        return replace(thing, full_mass=replace(full, value=value))

    def _own_estimate(self, *, sort: str) -> PhysicalThing:
        """
        :return: The same without what others say, and without asking anybody.
        """
        entry = self._entry(sort=sort)
        if entry is None or entry["answer"][AnswerField.FOUND] != Found.THING:
            return PhysicalThing(thing_name=sort, sort=sort)
        estimated = self.contract.read(sort, entry["answer"])
        traits = {
            each.trait_name: replace(each, said_by=entry["model"])
            for each in estimated.traits
        }
        for seen in self._observations_of(sort=sort):
            trait_name = TraitName(seen[ObservationField.TRAIT_NAME])
            if trait_name in traits:
                traits[trait_name] = traits[trait_name].confront(
                    observed=seen[ObservationField.OBSERVED],
                    source=seen[ObservationField.SOURCE],
                )
        return replace(estimated, **traits)

    def _entry(self, *, sort: str) -> dict[str, Any] | None:
        """
        :return: What is kept of a sort of thing, the newer file first.
        """
        kept = self._learned[KeptSort.ESTIMATES].get(sort)
        return kept or self._library[KeptSort.ESTIMATES].get(sort)

    def _ask(
        self, *, sort: str, known: Mapping[TraitName, Trait]
    ) -> dict[str, Any] | None:
        """
        Asks the language model about a sort of thing, and keeps what it says.

        :param known: What others know already. It is not asked for, and not kept here.
        """
        answer = self._asking.put(replace(self.contract, known=known), sort)
        if answer is None:
            return None
        self._asking.learned.append(sort)
        return self._learned.note(
            KeptSort.ESTIMATES, sort, answer, self._asking.model.name
        )

    def _observations_of(self, *, sort: str) -> Iterator[dict[str, Any]]:
        """
        :return: Everything that was seen of a sort of thing.
        """
        for each in self._learned[KeptSort.OBSERVATIONS].values():
            if each["answer"][ObservationField.SORT] == sort:
                yield each["answer"]

    # %% the domains of variables

    @property
    def forecasts(self) -> list[Forecast]:
        """
        Everything that was forecast so far.
        """
        return [*self._forecasts.values()]

    @property
    def stored(self) -> list[PhysicalThing | Trait | Forecast]:
        """
        Every sort of thing that is known, everything that was asked about, their
        traits, and all forecasts.
        """
        sorts = {
            sort: self._estimate(sort=sort)
            for kept in (self._library, self._learned)
            for sort in kept[KeptSort.ESTIMATES]
        }
        things = [*(sorts | self.things).values()]
        traits = [trait for each in things for trait in each.traits]
        return [*things, *traits, *self.forecasts]
