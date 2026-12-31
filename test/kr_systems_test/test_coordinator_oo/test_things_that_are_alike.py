"""
What was read for one thing is used for another one that is like it, and what a thing is
like just now counts.
"""

from dataclasses import dataclass
from typing import ClassVar

import pytest
from kr_systems.knowledge_core import Evidence, Trust

from kr_systems.coordinator_oo.experience import Experience, KnownMeaning
from kr_systems.coordinator_oo.structure import (
    Named,
    Nature,
    Part,
    Situation,
    Structure,
    Target,
    nature_told_by,
)
from kr_systems.coordinator_oo.words import Says

PHASE, SPEED = Named(name="lifting"), Target(field="speed")


@dataclass(frozen=True, kw_only=True)
class TraitOfTest(Structure):
    is_about_a_thing: ClassVar[bool] = True
    role: str
    trait: str

    @property
    def trait_of_a_thing(self):
        return self


def situation(kind="Mug", robot="PR2", action="Take") -> Situation:
    parts = Part(role="thing", kind=kind), Part(role="robot", kind=robot)
    return Situation(action=action, parts_in_it=parts)


def nature(*traits) -> Nature:
    said = [TraitOfTest(role="thing", trait=each) for each in ("solid", *traits)]
    return nature_told_by(said=said, things=situation().things)


def experience(*read, path=None) -> Experience:
    """
    :param read: What somebody read, and what the thing was like.
    """
    made = Experience(path=path)
    for says, like in read:
        made._keep(
            new=[
                KnownMeaning(
                    situation=situation(),
                    what=PHASE,
                    system="s",
                    target=SPEED,
                    says=says,
                    in_light_of=like,
                )
            ],
            by="a model",
            replaces=lambda new, old: new.in_light_of == old.in_light_of,
        )
    return made


def found(known, like, *, what=PHASE, **where):
    return known.meaning_for(
        situation=situation(**where), nature=like, what=what, target=SPEED
    )


def test_a_warning_counts_for_whatever_has_more_that_can_go_wrong():
    known = experience((Says.TAKE_CARE, nature("fragile")))
    other = found(known, nature("fragile", "tippable"), kind="Vase", robot="HSRB")
    assert other.says is Says.TAKE_CARE
    assert found(known, nature("tippable"), kind="Vase") is None


def test_what_was_of_no_matter_counts_for_whatever_has_less_that_can_go_wrong():
    known = experience((None, nature("fragile", "tippable")))
    assert found(known, nature("tippable"), kind="Box").says is None
    assert found(known, nature("tippable", "sharp"), kind="Knife") is None


def test_what_was_read_for_an_empty_one_is_not_used_for_a_full_one(tmp_path):
    path = tmp_path / "file.json"
    known = experience(
        (None, nature()), (Says.TAKE_CARE, nature("spillable")), path=path
    )
    for each in (known, Experience(path=path)):
        assert found(each, nature()).says is None
        assert found(each, nature("spillable")).says is Says.TAKE_CARE
        assert len(each.meanings_with_nothing) == 2


def test_the_careful_one_counts_if_two_differ():
    known = experience(
        (None, nature("fragile", "tippable")), (Says.TAKE_CARE, nature())
    )
    assert found(known, nature("fragile"), kind="Vase").says is Says.TAKE_CARE


def test_while_nobody_can_tell_what_a_thing_is_like_only_the_very_same_counts():
    known = experience((None, nature()), (Says.TAKE_CARE, nature("spillable")))
    unknown = nature_told_by(said=[PHASE], things=situation().things)
    assert unknown is None
    assert found(known, unknown, robot="HSRB").says is Says.TAKE_CARE
    assert found(known, unknown, kind="Thingumajig") is None


def test_what_was_read_while_nobody_could_tell_is_read_again_once_somebody_can():
    assert found(experience((None, None)), nature("fragile")) is None


@pytest.mark.parametrize("action", ["Take", "Put"])
def test_another_action_is_another_matter(action):
    known = experience((Says.TAKE_CARE, nature()))
    assert (found(known, nature(), action=action) is None) is (action == "Put")


# %% how far it can be relied on


def seen(agrees, **more):
    return Evidence(agrees=agrees, what="it was looked at", source="a run", **more)


def test_a_warning_goes_only_if_something_independent_speaks_against_it(tmp_path):
    path = tmp_path / "file.json"
    known = experience((Says.TAKE_CARE, nature()), path=path)
    (warning,) = known.meanings_with_nothing
    warning.said_by = "a model"
    warning.evidence = [seen(False, rests_on=("a model",))]
    assert found(known, nature()).trust is Trust.GUESSED
    warning.evidence.append(seen(False))
    assert found(known, nature()) is None
    warning.evidence.append(seen(True, is_simulation=False))
    assert found(known, nature()).trust is Trust.SEEN
    known._keep(new=[warning], by="a model")
    (again,) = Experience(path=path).meanings_with_nothing
    assert again.trust is Trust.SEEN and again.evidence == warning.evidence


def test_another_model_that_says_the_same_makes_it_surer_and_the_same_one_does_not():
    known = experience()
    for by, trust in (("a", Trust.GUESSED), ("a", Trust.GUESSED), ("b", Trust.AGREED)):
        read = KnownMeaning(
            situation=situation(),
            what=PHASE,
            system="s",
            target=SPEED,
            says=Says.TAKE_CARE,
            in_light_of=nature(),
            said_by=by,
        )
        known._keep(new=[read], by=by)
        assert found(known, nature()).trust is trust
