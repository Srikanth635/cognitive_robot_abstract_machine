"""
Asking for everything that the properties know, in KRROOD's entity query language (EQL) and like a world of CRAM.  :attr:`Properties.stored`
holds what is usual of every kind of thing, and all actions, and variables stand for those of a class::

    properties = Properties()
    vessel, thing = variable(Vessel, properties.stored), variable(Thing, properties.stored)
    action = variable(Action, properties.stored)

    entity(vessel).where(vessel.weight != None, vessel.weight < 0.1)            # light vessels
    entity(thing).where(IsFragile(thing=thing))                                 # what breaks
    set_of(action, thing).where(CanHarm(action=action, thing=thing))            # what can go wrong with what

All of this only reads.  Only inside of :meth:`Properties.asking` is a language model asked about what nobody has laid down here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import typing
from collections.abc import Iterator, Sequence
from pathlib import Path

from kr_systems import BasicFacts, Claim, Evidence, Finding, FindsOut, GoesByBasicFacts, InUse, KnowledgeSystem, Learned, Statement, Step
from kr_systems.finding_out import describing_words, more_general_names, spelled_as_class, words_in
from krrood.entity_query_language.factories import variable
from krrood.entity_query_language.predicate import symbolic_function
from krrood.patterns.called_positionally import called_positionally

from kr_systems.knowledge_systems.properties.actions import ACTIONS, Action, action_called
from kr_systems.knowledge_systems.properties.advice import Advice, advise
from kr_systems.knowledge_systems.properties.dispositions import DISPOSITIONS, Affordance, Disposition
from kr_systems.knowledge_systems.properties.deriving import typed
from kr_systems.knowledge_systems.properties.learning import (
    WORTH_ASKING,
    AboutThing,
    Hint,
    MaterialContract,
    ThingContract,
    alike,
    class_name,
    material_from,
    material_word,
    thing_from,
)
from kr_systems.knowledge_systems.properties.materials import FOLLOWS_FROM_MATERIAL, Material, materials
from kr_systems.knowledge_systems.properties.property import Origin, Property, Usual
from kr_systems.knowledge_systems.properties.telling import claims_of, usual_from
from kr_systems.knowledge_systems.properties.things import LAID_OUT, Substance, Thing, Vessel, kind_called, kinds, make_kind, meant_by, plain
from kr_systems.knowledge_systems.properties.values import DOES_NOT_APPLY, NoSuchName, NotKnown, PropertyError


class Properties(KnowledgeSystem, GoesByBasicFacts, FindsOut):
    """What is usual of the things in a household, and what the actions have to do with that."""

    def __init__(self, kinds: typing.Iterable[type[Thing]] = LAID_OUT, learned: Path | str | None = None):
        """
        :param kinds: the kinds of things to store what is usual of.
        :param learned: a file for what is learned with :meth:`asking`.  What is in it already is known from the start.  Without one it is
            forgotten with this object.
        :raises PropertyError: if that file is damaged.
        """
        self._things: dict[type[Thing], Thing] = {kind: kind(name=kind.__name__) for kind in kinds}
        self._actions: list[Action] = [action_called(kind) for kind in ACTIONS]
        self._materials: dict[str, Material] = {}
        """Those that were learned."""
        self._observed: dict[tuple[str, str, str], list[tuple[typing.Any, Evidence]]] = {}
        """By kind, thing and property: what the property was said to be at that time, and what was observed."""
        self._learned = Learned(learned, sorts=("things", "materials"), needs=("found",), error=PropertyError)
        for word, entry in self._learned["materials"].items():
            if entry["answer"]["found"] == "material" and word not in materials():
                self._materials[word] = material_from(word, entry["answer"], entry["model"])[0]
        self._own: dict[str, Thing] = {}
        """What was learned here, by the name of the kind, without what others say of it."""
        for name, entry in self._learned["things"].items():
            if entry["answer"]["found"] == "thing" and self._kind_named(name) is None:
                self._add_learned(name, entry["answer"], entry["model"])

    # One thing ------------------------------------------------------------------------------------

    def of(self, thing: typing.Any) -> Thing:
        """
        What is known of something: by the name of its kind, which can also be written like "milk carton", by its class, or for whatever
        else is recognised.  With the folder ``digital_twin`` that is also an annotation of the semantic digital twin, and then what the world says
        of it is taken into account.  With a variable it is a part of the query, like every symbolic function of EQL:
        ``properties.of(mug).fragile == True``.

        :raises NoSuchName: if there is no kind of that name, and nothing could be learned of it either.
        """
        return _everything_known(properties=self, thing=thing)

    @called_positionally
    def observe(
        self,
        thing: typing.Any,
        name: str,
        value: typing.Any,
        source: str,
        *,
        is_simulation: bool = True,
        rests_on: tuple[str, ...] = (),
    ) -> Property:
        """
        Holds something that was observed against what is known of a thing, and against what is usual for its kind::

            properties.observe(milk, "fill_level", 0.5, source="simulation").standing     # "disagreed", if it was said to be 0.9

        That changes the standing of these statements, and never what they say.  It counts only as long as they say the same: once the world
        tells something else, that is a new statement and nobody has looked yet.  It is kept as long as this object.

        :param value: a number in the unit of the property, a word, or whether it is so.
        :param is_simulation: whether nothing real was looked at.
        :param rests_on: the language models whose word went into the observation.
        :raises NoSuchName: if there is no such thing or property.
        """
        found = self.of(thing)
        if isinstance(found, NotKnown):
            raise NoSuchName(f"Nothing is known of {thing!r}, so nothing can be held against it.")
        stated = found.details(name)
        usual = self._things.get(type(found))
        for each in (found, *([usual] if usual is not None and usual.name != found.name else [])):
            if (said := each.details(name)).is_known:
                evidence = Evidence(
                    agrees=said.agrees_with(value), what=f"{name} {value} of {found.name}", source=source,
                    is_simulation=is_simulation, rests_on=rests_on,
                )  # fmt: skip
                self._observed.setdefault((each.kind, each.full_name or each.name, name), []).append((said.value, evidence))
                self._add_evidence(thing=each)
        return found.details(stated.name)

    def basic_facts(self) -> list[Claim]:
        return [claim for thing in self._things.values() for claim in claims_of(self._own.get(thing.kind, thing))]

    def go_by(self, shared: BasicFacts) -> None:
        super().go_by(shared)
        for kind in [each for each in self._things if each.__name__ in self._own]:
            del self._things[kind]
            entry = self._learned["things"][kind.__name__]
            self._add_learned(kind.__name__, entry["answer"], entry["model"])

    def _add_learned(self, name: str, answer: typing.Any, model: str) -> type[Thing]:
        """Makes a kind of what a model said and others know."""
        own, _ = thing_from(name, answer, model, self._known_materials)
        self._own[name] = own(name=name, further_materials=self._materials)
        kind, _ = thing_from(name, answer, model, self._known_materials, usual_from(self.told_by_others(name)))
        if issubclass(kind, Vessel) and (weight := self._usual_weight_with_contents(name=name)) is not None:
            kind = make_kind(name, kind, {"weight": weight}, kind.__doc__)
        self._add(kind=kind)
        return kind

    def _usual_weight_with_contents(self, *, name: str) -> Usual | None:
        """
        A model only says what a vessel weighs empty.

        :param name: What the vessel is called.
        :return: What the closest more general kind weighs as it is usually lifted, or None if nobody has said that of any.
        """
        weights = (type(each).usual("weight") for each in self._more_general(thing=name))
        return next((each for each in weights if each.value is not None), None)

    def _add_evidence(self, *, thing: Thing) -> Thing:
        """The same thing, with what was observed of it."""
        for (kind, name, about), seen in self._observed.items():
            if (kind, name) == (thing.kind, thing.full_name or thing.name):
                said = thing.properties[about]
                evidence = tuple(each for value, each in seen if type(value) is type(said.value) and value == said.value)
                thing.properties[about] = dataclasses.replace(said, evidence=evidence)
        return thing

    def _find(self, *, thing: typing.Any) -> Thing:
        """As :meth:`of`, outside of a query."""
        found = self._look_up(thing=thing)
        return self._add_evidence(thing=found) if isinstance(found, Thing) and self._observed else found

    def _look_up(self, *, thing: typing.Any) -> Thing | NotKnown:
        """As :meth:`of`, without what was observed."""
        if isinstance(thing, (Thing, NotKnown)):
            return thing
        if isinstance(thing, str):
            return self._of_kind(self._kind_named(thing) or self._learn(thing) or self._no_kind(thing))
        if isinstance(thing, type) and issubclass(thing, Thing):
            return self._of_kind(thing)
        return self._recognise(thing)

    def _of_kind(self, kind: type[Thing]) -> Thing:
        """Of a general kind, such as Vessel, only little is usual, so it is not among what is stored."""
        return self._things.get(kind) or kind(name=kind.__name__, further_materials=self._materials)

    def _kind_named(self, name: str) -> type[Thing] | None:
        """One that is laid down or was learned."""
        return next(
            (kind for kind in (*self._things, *kinds().values()) if plain(kind.__name__) == meant_by(name)), None
        )

    def _no_kind(self, name: str) -> typing.NoReturn:
        reason = next(
            (
                why
                for subject, why in (self._asking.problems if self._asking else {}).items()
                if plain(subject) == plain(f"thing {name}")
            ),
            None,
        )
        if reason:
            raise NoSuchName(f"There is no kind of thing {name!r}, and nothing was learned of it: {reason}")
        kind_called(name)
        raise NoSuchName(f"There is no kind of thing {name!r}.")

    def _recognise(self, thing: typing.Any) -> Thing:
        """
        What is known of something that is not of this system.  Whoever has a world of its own can say here what is in it.

        :raises TypeError: if it is nothing that has properties.
        """
        raise TypeError(f"{thing!r} is neither a kind of thing nor the name of one.")

    def kind(self, name: str) -> type[Thing]:
        """
        The class for a name, to be used like those that can be imported: ``variable(properties.kind("Mug"), properties.stored)``.  It is the
        only way to one that was learned.
        """
        return self._kind_named(name) or self._no_kind(name)

    def action(self, name: typing.Any) -> Action:
        """An action by its class, or by its name, also as CRAM calls it, such as PickUpAction."""
        return action_called(name)

    # What nobody has laid down ------------------------------------------------------------------------

    def forget(self, name: str) -> None:
        """
        Drops what was learned of a thing or material, so that it can be asked about again.

        :raises NoSuchName: if nothing was learned under that name.
        """
        words = [word for word in self._learned["materials"] if plain(word) == plain(name)]
        names = [each for each in self._learned["things"] if plain(each) == plain(name)]
        if not words and not names:
            raise NoSuchName(f"Nothing was learned of {name!r}.")
        for word in words:
            self._learned.forget("materials", word)
            self._materials.pop(word, None)
        for each in names:
            self._learned.forget("things", each)
            self._things = {kind: thing for kind, thing in self._things.items() if kind.__name__ != each}
        if words:
            self._work_out_again()

    @property
    def _known_materials(self) -> dict[str, Material]:
        return {**self._materials, **materials()}

    def _add(self, *, kind: type[Thing]) -> None:
        """Stores what is usual of a kind, instead of what was stored under that name before."""
        self._things = {each: thing for each, thing in self._things.items() if each is kind or each.__name__ != kind.__name__}
        self._things[kind] = self._add_evidence(thing=kind(name=kind.__name__, further_materials=self._materials))

    def _work_out_again(self) -> None:
        """What is usual of every kind, once more is known of the materials."""
        for kind in self._things:
            self._add(kind=kind)

    def _learn(self, name: str, hint: Hint | None = None) -> type[Thing] | None:
        """The kind of that name after asking for it, or None if nobody can be asked or there is no such thing."""
        if self._asking is None:
            return None
        if hint is None:  # somebody typed it
            known = {*kinds(), *(kind.__name__ for kind in self._things)}
            if alike(name, known):
                return None
            hint = Hint()
        try:
            name = class_name(name)
        except PropertyError:
            return None
        subject, model = f"thing {name}", self._asking.model.name
        said_before = next(((key, each) for key, each in self._learned["things"].items() if plain(key) == plain(name)), None)
        if said_before is not None:
            key, entry = said_before
            if entry["answer"]["found"] != "thing":
                self._asking.problems[subject] = f"{entry['model']} says that this is {entry['answer']['found']}."
                return None
            if entry["answer"]["sort"] in {sort.__name__ for sort in hint.sorts}:  # another program has learned it meanwhile
                return self._add_learned(key, entry["answer"], entry["model"])
            name = key  # it was asked about without the hint, and the answer does not fit that

        about = AboutThing(name=name, hint=hint, known=self._known_materials, told=usual_from(self.told_by_others(name)))
        answer = self._asking.put(ThingContract(), about)
        if answer is None:
            return None
        self._learned.note("things", name, answer, model)
        if answer["found"] != "thing":
            self._asking.problems[subject] = f"{model} says that this is {answer['found']}."
            return None
        kind, _ = thing_from(name, answer, model, self._known_materials)
        for word, share in kind.usual("material").chances.items():
            if share >= WORTH_ASKING:
                self._learn_material(word)
        kind = self._add_learned(name, answer, model)
        self._asking.learned.append(name)
        return kind

    def _learn_material(self, word: str) -> None:
        """Asks for a material that is not known yet, if anybody can be asked."""
        word = material_word(word)
        if self._asking is None or word in self._known_materials or word in self._learned["materials"]:
            return
        model = self._asking.model.name
        answer = self._asking.put(MaterialContract(), word)
        if answer is None:
            return
        self._learned.note("materials", word, answer, model)
        if answer["found"] == "material":
            self._materials[word] = material_from(word, answer, model)[0]
            self._asking.learned.append(word)
            self._work_out_again()

    # %% Finding out, step by step

    def learn_by_acting(
        self, *, thing: typing.Any, property_name: str, value: typing.Any, source: str, is_simulation: bool = True
    ) -> Finding:
        """As :meth:`~kr_systems.finding_out.FindsOut.learn_by_acting`, and it is held against what was known."""
        with self._without_asking():
            if self._known_or_none(thing=thing) is not None:
                self.observe(thing, property_name, value, source, is_simulation=is_simulation)
        return super().learn_by_acting(
            thing=thing, property_name=property_name, value=value, source=source, is_simulation=is_simulation
        )

    def _name_of(self, *, thing: typing.Any) -> str:
        if isinstance(thing, Thing):
            return thing.full_name or thing.name
        kind = self._kind_name_of(thing=thing)
        found = self._kind_named(kind)
        return spelled_as_class(words_in(kind)) if found is None else found.__name__

    def _kind_name_of(self, *, thing: typing.Any) -> str:
        """
        :return: What the kind of a thing is called by whoever asks, whether that is known here or not.
        """
        if isinstance(thing, str):
            return thing
        return thing.__name__ if isinstance(thing, type) else type(thing).__name__

    def _typed(self, *, property_name: str, value: typing.Any) -> typing.Any:
        Thing(name=Thing.__name__).details(property_name)
        return typed(property_name, value)

    def _known_or_none(self, *, thing: typing.Any) -> Thing | None:
        """
        :return: What :meth:`of` gives, or None where that has nothing to say.
        """
        if isinstance(thing, str) and self._kind_named(thing) is None and not self._may_ask:
            return None
        with contextlib.suppress(NoSuchName):
            found = self._find(thing=thing)
            return found if isinstance(found, Thing) else None
        return None

    def _look(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        known = self._known_or_none(thing=thing)
        if known is None:
            return None
        said = known.details(property_name)
        return self._finding(thing=thing, said=said, step=Step.LOOKED) if said.origin is Origin.WORLD else None

    def _recall(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        known = self._known_or_none(thing=thing)
        if known is None or not self._is_exactly(known=known, thing=thing):
            return None
        said = known.details(property_name)
        step = Step.WORKED_OUT if said.origin is Origin.DERIVED else Step.RECALLED
        return self._finding(thing=thing, said=said, step=step)

    def _is_exactly(self, *, known: Thing, thing: typing.Any) -> bool:
        """
        :return: Whether what is known is about such things themselves, and not about a more general kind.
        """
        named = self._kind_named(self._kind_name_of(thing=thing))
        return isinstance(thing, Thing) or known.contents is not None or named is type(known)

    def _work_out(self, *, thing: typing.Any, property_name: str) -> Finding | None:
        for known in self._more_general(thing=thing):
            said = known.details(property_name)
            if property_name in ("weight", "empty_weight") and self._is_of_unusual_material(known=known):
                continue
            reason = "its name says so" if said.origin is Origin.WORLD and known.annotation is None else said.because
            because = f"it is taken for {known.kind}: {reason}"
            found = self._finding(thing=thing, said=said, step=Step.WORKED_OUT, because=because)
            if found is not None:
                return dataclasses.replace(found, is_carried_over=True)
        return None

    def _more_general(self, *, thing: typing.Any) -> Iterator[Thing]:
        """
        :return: What is usual of the kinds that something can be taken for, the closest first.
        """
        name = self._kind_name_of(thing=thing)
        words = {material_word(each) for each in describing_words(name)}
        made_of = next((each for each in self._known_materials if each in words), None)
        names = tuple(dict.fromkeys((*more_general_names(name), *self.families_told_by_others(kind=name))))
        own = {each: kind for each in names if (kind := self._kind_named(each)) is not None}
        if self._kind_named(name) is None:
            names = (name, *names)
        for position, each in enumerate(names):
            sort = next((own[wider] for wider in names[position:] if wider in own), Thing)
            if (kind := own.get(each) or self._kind_told_by_others(names=names[position:], sort=sort)) is not None:
                said = {} if made_of is None or issubclass(kind, Substance) else {"material": made_of}
                yield kind(name=kind.__name__, further_materials=self._materials, **said)
        if not isinstance(thing, str) and (closest := self._known_or_none(thing=thing)) is not None:
            yield closest

    def _kind_told_by_others(self, *, names: Sequence[str], sort: type[Thing]) -> type[Thing] | None:
        """
        :param names: What it is called, and then what it is a sort of, the closest first.
        :param sort: The closest kind here that it is a sort of.
        :return: A kind that only the other systems know, as they know it, or None if they know nothing of it either.
        """
        name, *wider = names
        if not (told := usual_from(self.told_by_others(name))):
            return None
        for each in wider:
            told = usual_from(self.told_by_others(each)) | told
        return make_kind(name, sort, told, f"{name}, as the other systems know it.")

    @staticmethod
    def _is_of_unusual_material(*, known: Thing) -> bool:
        """
        :return: Whether the thing is made of something else than most of its kind, so that it does not weigh the same.
        """
        material = known.details("material")
        return material.origin is Origin.WORLD and material.value != type(known).usual("material").value

    def _finding(self, *, thing: typing.Any, said: Property, step: Step, because: str | None = None) -> Finding | None:
        """
        :return: A stored property as an answer, or None if nothing is said there.
        """
        if not said.is_known and said.value is not DOES_NOT_APPLY:
            return None
        return Finding(
            thing_name=self._name_of(thing=thing), property_name=said.name, value=said.value, step=step,
            because=because or said.because, source=said, evidence=said.evidence,
        )  # fmt: skip

    def _actions_affected_by(self, *, property_name: str) -> tuple[str, ...]:
        names = {property_name, *(FOLLOWS_FROM_MATERIAL if property_name == "material" else ())}
        affected = [
            each for each in DISPOSITIONS if each.trait in names or names & {condition.property for condition in each.rests_on}
        ]
        return tuple(
            action.name
            for action in self._actions
            if any(need.disposition in affected for need in action.needs)
            or any(danger.hazard in affected for danger in action.dangers)
        )

    # Everything, as domains and variables of EQL --------------------------------------------------------

    @property
    def stored(self) -> list[Thing | Action]:
        """What is usual of every kind of thing, and every action, as the domain of a variable."""
        return [*self._things.values(), *self._actions]

    @property
    def statements(self) -> list[Statement]:
        """Every single property of every kind of thing.  Those that rest on the word of a model are among the ``hypotheses``."""
        return [each for thing in self._things.values() for each in thing.properties.values()]

    def things(self) -> Thing:
        """Each call gives a variable of its own, so that two things can be compared in one query."""
        return variable(Thing, list(self._things.values()))

    def actions(self) -> Action:
        return variable(Action, self._actions)

    def materials(self) -> Material:
        return variable(Material, list(self._known_materials.values()))

    def all_properties(self) -> Property:
        """Every single property of every kind of thing, with how sure it is and where it comes from."""
        return variable(Property, self.statements)

    def dispositions(self) -> Disposition:
        return variable(Disposition, [each for thing in self._things.values() for each in thing.dispositions])

    def affordances(self) -> Affordance:
        return variable(Affordance, [each for thing in self._things.values() for each in thing.affordances])

    # Advice ---------------------------------------------------------------------------------------------

    def advice(self, action: typing.Any, **things: typing.Any) -> list[Advice]:
        """
        What to look out for when something is done with certain things::

            properties.advice("PickingUp", target="Mug")
            properties.advice(MovingAndPlacing, target=mug, destination=table)

        It is no more than advice.  Whoever does it decides.

        :param things: what plays each role: anything that :meth:`of` takes.  Roles can be left out.
        """
        return advise(action, {role: self.of(thing) for role, thing in things.items()})


_in_use: InUse[Properties] = InUse(Properties)
Properties.in_use = _in_use


def use(properties: Properties) -> Properties:
    """
    From now on the predicates, such as ``IsFragile(thing=...)``, go by this.  It is only needed for one with a file of learned things or
    with other kinds, since without it they go by ``Properties()``.
    """
    return _in_use.use(properties)


def use_otherwise(kind: type[Properties]) -> None:
    """What to make if nobody says what to use.  The folder ``digital_twin`` puts its own here, which can also read a world."""
    _in_use.use_otherwise(kind)


def in_use() -> Properties:
    """What the predicates go by."""
    return _in_use()


def known_of(thing: typing.Any) -> typing.Any:
    """What a predicate goes by for whatever it was given.  Actions are already what they are, and so is what is not known."""
    return thing if isinstance(thing, (Thing, Action, NotKnown)) else in_use().of(thing)


@symbolic_function
def _everything_known(*, properties: Properties, thing: typing.Any) -> Thing:
    """What these properties know of something, which can be a variable."""
    return properties._find(thing=thing)
