"""
The words that the coordinator has of its own.

None of them is about a household.
"""

from __future__ import annotations

from enum import StrEnum

# %% what is said and known


class Grade(StrEnum):
    """
    How good a fact about the world is.

    Only what is measured now can rule something out.
    """

    MEASURED = "measured now"
    NOTED = "noted earlier"
    USUAL = "usual"
    NOT_SEEN = "not seen"
    """
    Nobody has looked, or nothing could be seen.

    It never means no.
    """


class Says(StrEnum):
    """
    What a statement means for an option, or for how something is done.
    """

    FOR = "for"
    AGAINST = "against"
    TAKE_CARE = "take care"
    """
    It does not speak against anything, and says how to do it.
    """


# %% deciding


class By(StrEnum):
    """
    What settled a decision.

    The first that can does, in this order.
    """

    WORLD = "the world"
    CARE = "a warning"
    EXPERT = "the expert"
    REASONING = "reasoning"
    USUAL = "nothing to mind"
    """
    Nobody asked for anything else, so a number stays as the robot has it.
    """

    FAILED_TRY = "a try that failed"
    """
    What would have been taken did not work, and nobody could say what else fits.
    """

    BOUND = "a bound that was worked out"
    """
    What was decided before was less careful than a system has worked out.
    """

    PRECAUTION = "precaution"
    """
    A system that could have warned broke, so it is done as carefully as can be.
    """

    A_TRY = "a try in simulation"
    """
    It is the option that lost, taken to learn from it.
    """

    NOBODY = "nobody"
    """
    Nothing is left, or nobody could be asked.

    The robot stops and says so.
    """


class IfSystemBreaks(StrEnum):
    """
    What is done if a system breaks that could have warned.
    """

    GO_ON_CAREFULLY = "go on as carefully as can be"
    """
    The careful values are taken, and each says that its risk is not known.
    """

    HOLD_STILL = "hold still"
    """
    The step is not ready.
    """


# %% why a try failed


class Trouble(StrEnum):
    """
    What went wrong in a try.
    """

    NOT_CARRIED_OUT = "could not be carried out"
    """
    The movement did not get on, although nothing stood in its way.
    """

    TOUCHED = "touched something"
    LOST = "lost the thing"
    NOT_AS_WANTED = "did not end as wanted"


class Rather(StrEnum):
    """
    Where to look for another number after one has failed.
    """

    HIGHER = "a higher one"
    LOWER = "a lower one"
    ANOTHER = "another one"


# %% how it ended


class Ended(StrEnum):
    """
    How a step ended, held against what was written down before it.
    """

    AS_WANTED = "as wanted"
    SECOND_BEST = "second best"
    """
    As wanted, but not with what the expert would have liked most.
    """

    NOT_AS_WANTED = "not as wanted"
    NOT_DONE = "not done"
    CANNOT_TELL = "cannot tell"

    @property
    def is_well(self) -> bool:
        """
        Whether everything that had to be so was so.
        """
        return self in (Ended.AS_WANTED, Ended.SECOND_BEST)


class Mistake(StrEnum):
    """
    Whose mistake it was.

    The first that applies counts, in this order.
    """

    A_FACT = "a fact about the world was wrong"
    THE_WAY = "a decision never reached the action"
    THE_MOTION = "the motion failed"
    A_STATEMENT = "a system said something that turned out wrong"
    THE_COORDINATOR = "all that was said held, and it still went wrong"
    OPEN = "nobody can tell"
    """
    It counts against nobody.
    """

    @property
    def says_nothing_about_who_was_right(self) -> bool:
        """
        Whether it lies outside of what was said and decided, so that nobody can be
        judged by it.
        """
        return self in (Mistake.A_FACT, Mistake.THE_WAY, Mistake.THE_MOTION)


# %% what a language model can answer


class Requirement(StrEnum):
    """
    What something has to be like after a step for the step to count as done well.
    """

    SO = "so"
    NOT_SO = "not so"
    EITHER_WAY = "either way"
    """
    The step can have been done well whether it is so or not.
    """


class NoSingleOption(StrEnum):
    """
    What can be answered in the place of one of the options.
    """

    NONE = "none of them"
    ANY = "any of them"
    """
    All are good, and nothing tells them apart.
    """


class OfWhich(StrEnum):
    """
    What a question to the world can be asked of in the place of one thing.
    """

    EVERY_OPTION = "every option"
    """
    All options that are left and that it can be asked of, to hold them against each
    other.
    """


class NothingFits(StrEnum):
    """
    What can be answered if nothing on a list fits.
    """

    NOTHING = "nothing of that"


class YesOrNoAnswer(StrEnum):
    """
    The answer to a question that can only be answered with yes or no.
    """

    YES = "yes"
    NO = "no"
