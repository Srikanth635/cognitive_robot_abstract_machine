"""
Which action of CRAM carries out which action of the frames.
"""

from __future__ import annotations

import json

import pytest
from coraplex.robot_plans.actions.core.container import OpenAction
from kr_systems import Prepared
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate

from kr_systems.planner.execution.carrying_out import KNOWN_SKILLS
from kr_systems.planner.execution.skills import CramAction, Skill, SkillBook, actions_of_cram, misfits
from kr_systems.planner.execution.statements import action_that_goes_there


@pytest.fixture
def placing(settings):
    """
    An action of the frames.
    """
    return settings.frames.catalogue.find("Placing")


def saying(*proposals: tuple[str, dict[str, str]]) -> Prepared:
    """
    :return: A model that proposes these actions of CRAM.
    """
    data = [
        {
            "because": "",
            "action": name,
            "fields": [{"field": f, "role": r} for f, r in roles.items()],
        }
        for name, roles in proposals
    ]
    return Prepared(answers={"Placing": {"proposals": data}})


FITS = ("PlaceAction", {"graspable": "target", "goal_pose": "destination"})


def test_cram_says_itself_what_it_can_do():
    opening = CramAction.from_class(OpenAction)
    (grasp,) = opening.about
    assert grasp.name == "grasp_candidate"
    assert grasp.holds(GraspCandidate)
    assert "CuttingAction" in actions_of_cram()


@pytest.mark.parametrize(
    "name, whole",
    [
        ("PickUpAction", "MoveAndPickUpAction"),
        ("PlaceAction", "MoveAndPlaceAction"),
        ("OpenAction", "MoveAndOpenAction"),
    ],
)
def test_action_that_goes_there_is_found_by_its_parts(name, whole):
    found = action_that_goes_there(action=actions_of_cram()[name])
    assert found.name == whole


def test_action_without_one_that_goes_there():
    assert action_that_goes_there(action=actions_of_cram()["CloseAction"]) is None


def test_link_is_asked_for_once(tmp_path, placing):
    path = tmp_path / "skills.json"
    book = SkillBook(path=path, model=saying(FITS))
    (skill,) = book.skills_for(frame=placing, changes=())
    assert (skill.action, skill.roles) == FITS
    (kept,) = SkillBook(path=path).skills_for(frame=placing, changes=())
    assert kept.action == "PlaceAction"


@pytest.mark.parametrize(
    "roles, problem",
    [
        ({"graspable": "target"}, "goal_pose of PlaceAction is not filled"),
        ({"graspable": "target", "goal_pose": "sink"}, "has no role sink"),
        ({**FITS[1], "speed": "target"}, "has no field speed"),
    ],
)
def test_link_that_does_not_fit_is_not_used(placing, roles, problem):
    skill = Skill(frame="Placing", action="PlaceAction", roles=roles, proposed_by="")
    kinds = {each.name: str(each.kind) for each in placing.roles}
    assert problem in " ".join(misfits(skill=skill, roles=kinds))
    book = SkillBook(model=saying(("PlaceAction", roles)))
    assert book.skills_for(frame=placing, changes=()) == []


def test_link_that_fails_is_given_up_and_one_that_works_comes_first(placing):
    other = ("InsertScrewAction", {**FITS[1], "counterpart": "destination"})
    book = SkillBook(model=saying(other, FITS))
    first, second = book.skills_for(frame=placing, changes=())
    book.observe(skill=second, succeeded=True)
    assert book.skills_for(frame=placing, changes=())[0] is second
    for _ in range(2):
        book.observe(skill=first, succeeded=False)
    assert book.skills_for(frame=placing, changes=()) == [second]


def test_every_known_link_fits_cram_and_the_frames(settings):
    book = SkillBook(path=KNOWN_SKILLS, is_kept=False)
    assert len(book.skills) == len(json.loads(KNOWN_SKILLS.read_text())) > 50
    for name, known in book.skills.items():
        frame = settings.frames.catalogue.find(name)
        kinds = {each.name: str(each.kind) for each in frame.roles}
        assert [misfits(skill=each, roles=kinds) for each in known] == [[]] * len(known)
