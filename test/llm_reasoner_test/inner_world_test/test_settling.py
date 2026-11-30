"""
What moves in the mirror while nothing is commanded: a world at rest reports nothing, a
body held up by nothing reports how it falls.
"""

from __future__ import annotations

from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.settling import SettlingCheck

from .box_worlds import BoxOnATable


# %% settling
def test_a_world_at_rest_reports_no_uncommanded_motion(mirror: PhysicsMirror):
    report = SettlingCheck().report_uncommanded_motion(mirror=mirror)

    assert report.uncommanded_motions == []


def test_a_box_in_the_air_reports_its_fall(
    mirror: PhysicsMirror, box_on_a_table: BoxOnATable
):
    box_on_a_table.put_box(z=0.3)

    report = SettlingCheck().report_uncommanded_motion(mirror=mirror)

    assert [motion.degree_of_freedom_name for motion in report.uncommanded_motions] == [
        str(box_on_a_table.box.parent_connection.z.name)
    ]
    assert report.uncommanded_motions[0].displacement > report.check.tolerance


def test_the_report_names_the_check_it_was_made_with(mirror: PhysicsMirror):
    check = SettlingCheck(duration=0.5, tolerance=0.01)

    report = check.report_uncommanded_motion(mirror=mirror)

    assert report.check == check


def test_settling_leaves_the_mirror_where_it_was(
    mirror: PhysicsMirror, box_on_a_table: BoxOnATable
):
    box_on_a_table.put_box(z=0.3)

    SettlingCheck().report_uncommanded_motion(mirror=mirror)

    assert (
        float(
            mirror.world.get_kinematic_structure_entity_by_id(
                box_on_a_table.box.id
            ).global_pose.z
        )
        == 0.3
    )
