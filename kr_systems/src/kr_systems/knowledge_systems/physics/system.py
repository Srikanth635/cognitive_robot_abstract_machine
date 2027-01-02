"""
Where everything is asked for.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from kr_systems import (
    NOT_KNOWN,
    BasicFact,
    Claim,
    Evidence,
    Finding,
    FindsOut,
    GoesByBasicFacts,
    InUse,
    KnowledgeSystem,
    Learned,
    NotKnown,
    Step,
)
from kr_systems.basic_facts import same_type
from kr_systems.finding_out import describing_words, more_general_names
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Any, Hashable, Iterator, Mapping, TypeVar

from kr_systems.knowledge_systems.physics.exceptions import (
    ImpossibleObservation,
    StateOfNoSingleThing,
    ThingNotRecognized,
)
from kr_systems.knowledge_systems.physics.forecasts import (
    CrushForecast,
    Forecast,
    GripForecast,
    LandingForecast,
    PushForecast,
    SpillForecast,
)
from kr_systems.knowledge_systems.physics.questions import (
    AnswerField,
    EstimateTraits,
    Found,
)
from kr_systems.knowledge_systems.physics.telling import claims_of, traits_told
from kr_systems.knowledge_systems.physics.things import (
    Origin,
    PhysicalThing,
    Trait,
    TraitName,
)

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
    IS_SIMULATION = "is_simulation"
    RESTS_ON = "rests_on"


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

    identity: str | None = None
    """
    What tells this very thing from all others, or None for a sort of thing.
    """

    more_general: tuple[str, ...] = ()
    """
    What else it is known to be a sort of, the closest first.
    """

    material: str | None = None
    """
    What it is made of, if somebody noted that.
    """

    measured_traits: Mapping[TraitName, Trait] = field(default_factory=dict)
    """
    What the world says of it.
    """

    @property
    def key(self) -> tuple[str, bool]:
        """
        What it is kept under, so that a thing is never taken for a sort of that name.
        """
        if self.identity is None:
            return same_type(self.sort), False
        return self.identity, True


# %% the system


@dataclass(eq=False, kw_only=True)
class PhysicsSystem(KnowledgeSystem, GoesByBasicFacts, FindsOut):
    """
    Says what will happen to a thing, and which press or speed is enough::

        physics = PhysicsSystem()
        grip = physics.forecast(
            forecast_type=GripForecast, thing="drinking glass", setting=12.0
        )
        grip.goes_well                              # True, False or not known
        grip.careful_setting(wanted_margin=1.5)     # the press that is enough

    The outcome is always worked out. A language model only estimates traits that
    nobody has measured, and only inside of :meth:`~KnowledgeSystem.asking`, if they do
    not follow from a more general kind either.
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

    _things: dict[tuple[str, bool], PhysicalThing] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    Everything that was asked about, as it was known last, by its key.
    """

    _descriptions: dict[PhysicalThing, Description] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was known of each of these before anybody was asked.
    """

    _forecasts: dict[Hashable, Forecast] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    Everything that was forecast, by what it is about.
    """

    _observed_traits: dict[tuple[str, bool], dict[TraitName, Trait]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What was seen on single things, by their keys.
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
        self._learned = Learned(
            self.learned_path, sorts=tuple(KeptSort), sets_damaged_aside=True
        )
        self._library = Learned(self.library_path, sorts=tuple(KeptSort))

    # %% what is asked

    def describe(self, *, thing: Any) -> Description:
        """
        :param thing: What somebody asks about: here, the name of a sort of thing, or
            something from :attr:`stored`.
        :return: What is known of it before anybody is asked.
        :raises ThingNotRecognized: If it is nothing that this system can read.
        """
        if isinstance(thing, PhysicalThing):
            by_name = Description(
                thing_name=thing.thing_name, sort=thing.sort, identity=thing.identity
            )
            return self._descriptions.get(thing, by_name)
        if not isinstance(thing, str):
            raise ThingNotRecognized(given_type=type(thing))
        return Description(thing_name=thing, sort=thing)

    def look_up(self, *, thing: Any) -> PhysicalThing:
        """
        :param thing: Whatever :meth:`describe` takes, or something from here.
        :return: All that is known of it now. What the world says counts most, then what
            was seen on this very thing, then the estimate for its sort, and then what
            is so for a more general kind.
        """
        if isinstance(thing, PhysicalThing):
            return thing
        described = self.describe(thing=thing)
        found = self._seen_as(
            described=described, usual=self._estimate(described=described)
        )
        known = self._things.get(described.key)
        if known is not None and known.is_same(other=found):
            return known
        self._descriptions.pop(known, None)
        self._things[described.key] = found
        self._descriptions[found] = described
        return found

    def _seen_as(
        self, *, described: Description, usual: PhysicalThing
    ) -> PhysicalThing:
        """
        :param usual: What is known of its sort.
        :return: The thing itself, for which counts what was seen on it and what the
            world says.
        """
        return replace(
            usual,
            thing_name=described.thing_name,
            sort=described.sort,
            identity=described.identity,
            **self._observed_traits.get(described.key, {}) | described.measured_traits,
        )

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
        self,
        *,
        thing: Any,
        trait_name: TraitName,
        observed: float,
        source: str,
        is_simulation: bool = True,
        rests_on: tuple[str, ...] = (),
    ) -> None:
        """
        Takes in what was measured on a thing.

        From now on that is what the thing has, and the range for its sort gets wide
        enough for it.

        :param thing: Whatever :meth:`describe` takes.
        :param trait_name: What was measured.
        :param observed: How much it is, in the units of the SI.
        :param source: Who or what measured it.
        :param is_simulation: Whether nothing real was looked at.
        :param rests_on: The language models whose estimates went into it.
        :raises ImpossibleObservation: If nothing can have that.
        :raises StateOfNoSingleThing: If it says how one thing is now, but no single
            thing was given.
        """
        trait_name = self._observable(name=trait_name)
        observed = self._typed(property_name=trait_name, value=observed)
        described = self.describe(thing=thing)
        if described.identity is not None:
            evidence = Evidence(
                agrees=True,
                what=f"{trait_name} {observed:.3g}",
                source=source,
                is_simulation=is_simulation,
                rests_on=rests_on,
            )
            seen = self._observed_traits.setdefault(described.key, {})
            seen[trait_name] = Trait.from_measurement(
                trait_name=trait_name,
                measured=observed,
                origin=Origin.OBSERVED,
                evidence=(evidence,),
            )
        if trait_name.is_state:
            if described.identity is None:
                raise StateOfNoSingleThing(trait_name=trait_name, sort=described.sort)
            return
        self._learned.note(
            KeptSort.OBSERVATIONS,
            uuid4().hex,
            {
                ObservationField.SORT: described.sort,
                ObservationField.TRAIT_NAME: trait_name,
                ObservationField.OBSERVED: observed,
                ObservationField.SOURCE: source,
                ObservationField.IS_SIMULATION: is_simulation,
                ObservationField.RESTS_ON: [*rests_on],
            },
            None,
        )

    @staticmethod
    def _observable(*, name: str) -> TraitName:
        """
        :return: The trait that is measured when somebody says so. What a thing weighs
            now follows from other traits, unless it was measured itself.
        """
        trait_name = TraitName.from_name(name=name)
        return TraitName.MEASURED_MASS if trait_name is TraitName.MASS else trait_name

    # %% finding out, step by step

    def learn_by_acting(
        self,
        *,
        thing: Any,
        property_name: str,
        value: Any,
        source: str,
        is_simulation: bool = True,
    ) -> Finding:
        """
        As :meth:`~kr_systems.finding_out.FindsOut.learn_by_acting`, but kept as
        :meth:`observe` does.

        So what was seen on one thing also says something of its sort.
        """
        self.observe(
            thing=thing,
            trait_name=property_name,
            observed=value,
            source=source,
            is_simulation=is_simulation,
        )
        return self.find_out(thing=thing, property_name=property_name)

    def _name_of(self, *, thing: Any) -> str:
        described = self.describe(thing=thing)
        return described.identity or described.sort

    def _typed(self, *, property_name: str, value: Any) -> float:
        possible = TraitName.from_name(name=property_name).possible_range
        if not possible.contains(item=value):
            raise ImpossibleObservation(
                trait_name=property_name,
                observed=value,
                possible=f"above 0 and at most {possible.upper:g}",
            )
        return float(value)

    def _look(self, *, thing: Any, property_name: str) -> Finding | None:
        measured = self.describe(thing=thing).measured_traits
        found = measured.get(self._observable(name=property_name))
        return self._finding(
            thing=thing,
            property_name=property_name,
            value=found,
            step=Step.LOOKED,
            because="the world says so",
        )

    def _recall_trial(self, *, thing: Any, property_name: str) -> Finding | None:
        """
        As :meth:`~kr_systems.finding_out.FindsOut._recall_trial`, from what
        :meth:`observe` took in.
        """
        observed = self._observed_traits.get(self.describe(thing=thing).key, {})
        found = observed.get(self._observable(name=property_name))
        return self._finding(
            thing=thing,
            property_name=property_name,
            value=found,
            step=Step.TRIED,
            because="it was observed on this very thing",
        )

    def _recall(self, *, thing: Any, property_name: str) -> Finding | None:
        described = self.describe(thing=thing)
        if self._may_ask:
            self._estimate(described=described)
        usual = self._widened(known=self._known_of(sort=described.sort))
        return self._finding(
            thing=thing,
            property_name=property_name,
            value=self._seen_as(described=described, usual=usual).trait_called(
                trait_name=TraitName.from_name(name=property_name)
            ),
            step=Step.RECALLED,
            because=f"usual for {described.sort}",
        )

    def _work_out(self, *, thing: Any, property_name: str) -> Finding | None:
        described = self.describe(thing=thing)
        usual = self._estimate(described=described)
        found = self._finding(
            thing=thing,
            property_name=property_name,
            value=self._seen_as(described=described, usual=usual).trait_called(
                trait_name=TraitName.from_name(name=property_name)
            ),
            step=Step.WORKED_OUT,
            because="it is taken over from a more general kind",
        )
        return None if found is None else replace(found, is_carried_over=True)

    def _finding(
        self,
        *,
        thing: Any,
        property_name: str,
        value: Trait | NotKnown | None,
        step: Step,
        because: str,
    ) -> Finding | None:
        """
        :param value: What was found, if anything.
        :param step: The step in which it was found, unless the trait itself says that
            it follows from others or was seen.
        :return: The answer, or None if nothing was found.
        """
        if value is None or value is NOT_KNOWN:
            return None
        about = {
            "thing_name": self._name_of(thing=thing),
            "property_name": property_name,
        }
        if isinstance(value, NotKnown):
            return Finding(value=value, step=step, because=because, **about)
        if value.origin is Origin.DERIVED:
            step, because = Step.WORKED_OUT, "it follows from other traits"
        elif value.origin is Origin.OBSERVED and step is not Step.TRIED:
            step, because = Step.TRIED, "it was observed on such a thing"
        return Finding(
            value=value.value,
            step=step,
            because=because,
            source=value,
            evidence=value.evidence,
            **about,
        )

    def _actions_affected_by(self, *, property_name: str) -> tuple[str, ...]:
        name = TraitName.from_name(name=property_name)
        masses = (
            TraitName.EMPTY_MASS,
            TraitName.FULL_MASS,
            TraitName.MEASURED_MASS,
            TraitName.FILL_LEVEL,
        )
        names = {name, TraitName.MASS} if name in masses else {name}
        kinds = (
            GripForecast,
            CrushForecast,
            PushForecast,
            LandingForecast,
            SpillForecast,
        )
        return tuple(
            dict.fromkeys(
                str(action)
                for kind in kinds
                if names & {*kind.used_trait_names}
                for action in kind.affected_actions
            )
        )

    # %% what others can know from here

    def basic_facts(self) -> list[Claim]:
        """
        :return: Size and weight of every sort that was estimated, and of every single
            thing that was measured. Nobody is asked for more.
        """
        known = [
            self._widened(known=self._own_estimate(sort=each))
            for each in self._estimated_sorts
        ]
        single = [each for each in self._things.values() if each.identity is not None]
        measured = (claim for each in single for claim in claims_of(each))
        return [claim for each in known for claim in claims_of(each)] + [
            claim for claim in measured if claim.thing is not None
        ]

    # %% what is known of a sort

    def _estimate(self, *, described: Description) -> PhysicalThing:
        """
        :return: What is so for such things: as it is known of their sort, else as it is
            of a more general kind, widened by what was seen. Only for what is missing
            then, a model is asked if that is allowed.
        """
        sort = described.sort
        found = self._fill_from_more_general(
            known=self._known_of(sort=sort), described=described
        )
        missing = [
            each.trait_name
            for each in self.contract.estimated_traits
            if each.trait_name not in described.measured_traits
            and found.trait_called(trait_name=each.trait_name) is NOT_KNOWN
        ]
        if missing and self._may_ask and self._entry(sort=sort) is None:
            self._ask(sort=sort, known=traits_told(self.told_by_others(sort)))
            found = self._fill_from_more_general(
                known=self._known_of(sort=sort), described=described
            )
        return self._widened(known=self._not_lighter_when_full(thing=found))

    def _known_of(self, *, sort: str) -> PhysicalThing:
        """
        :return: What a model estimated for exactly this sort of thing, and what others
            say of it if that counts more. Nobody is asked.
        """
        own = self._own_estimate(sort=sort)
        better = {
            name: trait
            for name, trait in traits_told(self.told_by_others(sort)).items()
            if not isinstance(here := own.trait_called(trait_name=name), Trait)
            or (trait.said_by is None and here.said_by is not None)
        }
        mass = better.get(TraitName.EMPTY_MASS)
        if mass is not None and self._is_never_emptied(thing=own):
            better[TraitName.FULL_MASS] = replace(mass, trait_name=TraitName.FULL_MASS)
        return self._not_lighter_when_full(thing=replace(own, **better))

    def _fill_from_more_general(
        self, *, known: PhysicalThing, described: Description
    ) -> PhysicalThing:
        """
        :return: The same, and what is not known of it as it is for the closest more
            general kind of which that is known.
        """
        missing = {
            each.trait_name
            for each in self.contract.estimated_traits
            if known.trait_called(trait_name=each.trait_name) is NOT_KNOWN
        }
        if not missing:
            return known
        found: dict[TraitName, Trait | NotKnown] = {}
        material = self._material_of(described=described)
        for name in self._more_general_than(described=described):
            general = self._widened(known=self._known_of(sort=name))
            is_alike = material is None or material in self._usual_materials(sort=name)
            for trait_name in missing - found.keys():
                trait = general.trait_called(trait_name=trait_name)
                if trait is NOT_KNOWN or not (
                    is_alike or not trait_name.depends_on_material
                ):
                    continue
                is_trait = isinstance(trait, Trait)
                found[trait_name] = (
                    replace(trait, is_carried_over=True) if is_trait else trait
                )
        return replace(known, **found)

    def _more_general_than(self, *, described: Description) -> tuple[str, ...]:
        """
        :return: What such a thing is a sort of, the closest first: by its class, by its
            name, and then as the other systems say.
        """
        sort = described.sort
        names = (
            *described.more_general,
            *more_general_names(sort),
            *self.families_told_by_others(kind=sort),
        )
        return tuple(
            {same_type(each): each for each in reversed(names)}[key]
            for key in dict.fromkeys(map(same_type, names))
            if key != same_type(sort)
        )

    def _material_of(self, *, described: Description) -> str | None:
        """
        :return: What it is made of, if that was noted, or if its name says it with a
            word that another system knows as a material.
        """
        if described.material is not None or self.shared is None:
            return described.material
        materials = {
            word
            for claim in self.shared.claims
            if claim.fact is BasicFact.MATERIAL
            for word in claim.value.words
        }
        words = describing_words(described.sort)
        return next((each for each in words if each in materials), None)

    def _usual_materials(self, *, sort: str) -> frozenset[Any]:
        """
        :return: What the other systems say that such things are made of.
        """
        told = self.told_by_others(sort).get(BasicFact.MATERIAL)
        return frozenset() if told is None else told.value.words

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
        value = Trait.closed_range(
            lower=max(empty.value.lower, full.value.lower),
            upper=max(empty.value.upper, full.value.upper),
        )
        return replace(thing, full_mass=replace(full, value=value))

    def _own_estimate(self, *, sort: str) -> PhysicalThing:
        """
        :return: What a model estimated, without what others say or was seen.
        """
        entry = self._entry(sort=sort)
        if entry is None or entry["answer"][AnswerField.FOUND] != Found.THING:
            return PhysicalThing(thing_name=sort, sort=sort)
        estimated = self.contract.read(sort, entry["answer"])
        traits = {
            each.trait_name: replace(each, said_by=entry["model"])
            for each in estimated.traits
        }
        return replace(estimated, **traits)

    def _widened(self, *, known: PhysicalThing) -> PhysicalThing:
        """
        :return: The same, with ranges that are wide enough for everything that was seen
            of such things. What nobody has said is as it was seen, which is only a
            guess for another thing of that sort.
        """
        traits: dict[TraitName, Trait] = {}
        for seen in self._observations_of(sort=known.sort):
            trait_name = TraitName(seen[ObservationField.TRAIT_NAME])
            observed = seen[ObservationField.OBSERVED]
            before = traits.get(trait_name, known.trait_called(trait_name=trait_name))
            if not isinstance(before, Trait):
                before = replace(
                    Trait.from_measurement(
                        trait_name=trait_name,
                        measured=observed,
                        origin=Origin.OBSERVED,
                    ),
                    is_carried_over=True,
                )
            traits[trait_name] = before.confront(
                observed=observed,
                source=seen[ObservationField.SOURCE],
                is_simulation=seen.get(ObservationField.IS_SIMULATION, True),
                rests_on=tuple(seen.get(ObservationField.RESTS_ON, ())),
            )
        return replace(known, **traits)

    @property
    def _estimated_sorts(self) -> list[str]:
        """
        Every sort of thing of which an estimate is kept that can be used.
        """
        kept = (self._library, self._learned)
        sorts = {sort for each in kept for sort in each[KeptSort.ESTIMATES]}
        return [each for each in sorted(sorts) if self._entry(sort=each) is not None]

    def _entry(self, *, sort: str) -> dict[str, Any] | None:
        """
        :return: What is kept of a sort of thing, the newer file first, however the name
            is written. What cannot be right is left out.
        """
        for kept in (self._learned, self._library):
            entries = kept[KeptSort.ESTIMATES]
            alike = (
                each
                for each in entries
                if each != sort and same_type(each) == same_type(sort)
            )
            for name in (sort, *alike):
                entry = entries.get(name)
                if entry and self.contract.can_be_kept(sort, entry["answer"]):
                    return entry
        return None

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
        :return: Everything that was seen of a sort of thing and can be so.
        """
        for each in self._learned[KeptSort.OBSERVATIONS].values():
            answer = each["answer"]
            if same_type(answer[ObservationField.SORT]) != same_type(sort):
                continue
            trait_name = TraitName.from_name(name=answer[ObservationField.TRAIT_NAME])
            is_possible = trait_name.possible_range.contains(
                item=answer[ObservationField.OBSERVED]
            )
            if is_possible and not trait_name.is_state:
                yield answer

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
            described.key: self._estimate(described=described)
            for each in self._estimated_sorts
            for described in [Description(thing_name=each, sort=each)]
        }
        things = [*(sorts | self._things).values()]
        traits = [trait for each in things for trait in each.traits]
        return [*things, *traits, *self.forecasts]
