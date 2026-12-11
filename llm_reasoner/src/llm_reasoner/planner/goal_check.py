"""
How far an activity is done in one home: for the activity and for each set of things it
gives a person or a place, which slots a thing of the home fills so that the stated
conditions hold, and which are still open.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.planner.activity import ActivityStereotype

from llm_reasoner.planner.home_to_check import HomeToCheck
from llm_reasoner.planner.frame_checks import GoalCheck
from llm_reasoner.planner.home_frames import HomeFrames
from llm_reasoner.planner.frame_laying import FrameLaying, LaidActivity, LaidFrame


# %% the check
@dataclass(kw_only=True)
class GoalChecker:
    """
    Checks how far an activity is done in a home, from the description written for that
    home.
    """

    home: HomeToCheck
    """
    The home asked.
    """

    def check(self, *, stereotype: ActivityStereotype) -> GoalCheck:
        """
        :param stereotype: The description of an activity as written for the home.
        :return: How what the activity needs once stands, and how each set of things
            stands, one set for each filler its slot needs.
        :raises ActivityWithoutOneFrame: When the description holds no frame for the
            activity as a whole, or several.
        """
        laid = self.laid_frames(stereotype=stereotype)
        return GoalCheck(
            activity=laid.activity.check, sets=[each.check for each in laid.sets]
        )

    def laid_frames(self, *, stereotype: ActivityStereotype) -> LaidActivity:
        """
        :param stereotype: The description of an activity as written for the home.
        :return: The frame of what the activity needs once and the frame of each set,
            one set for each filler its slot needs, as the home's things lay them.
        :raises ActivityWithoutOneFrame: When the description holds no frame for the
            activity as a whole, or several.
        """
        frames = HomeFrames(stereotype=stereotype)
        whole = frames.frame_of_the_activity()
        activity = FrameLaying(
            home=self.home,
            frame=whole,
            slots=frames.slots_filled_by_things(frame=whole),
            conditions=list(whole.filler_condition),
        ).laid()
        sets: list[LaidFrame] = []
        taken = activity.things_taken
        for slot in whole.has_slot:
            if slot.filler_frame is None:
                continue
            for _ in range(slot.minimum_count or 0):
                one_set = FrameLaying(
                    home=self.home,
                    frame=slot.filler_frame,
                    slots=frames.slots_filled_by_things(frame=slot.filler_frame),
                    conditions=[
                        *slot.filler_frame.filler_condition,
                        *whole.filler_condition,
                    ],
                    things_laid_outside=activity.things_by_entity,
                    things_taken=taken,
                ).laid()
                taken = one_set.things_taken
                sets.append(one_set)
        return LaidActivity(activity=activity, sets=sets)
