"""
The errors of asking the belief state and of deriving quantities from its world.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.exceptions import LLMReasonerError


# %% what a question names
@dataclass(kw_only=True)
class UnknownKind(LLMReasonerError):
    """
    A kind was asked about that no individual of the world is of.
    """

    kind_name: str
    """
    The name of the kind asked about.
    """

    def error_message(self) -> str:
        return f"the world holds no individual of a kind named {self.kind_name}"

    def suggest_correction(self) -> str:
        return (
            "ask for the kinds the world holds, and name one of them exactly as it is "
            "written there"
        )


@dataclass(kw_only=True)
class HandleNamesOtherKind(LLMReasonerError):
    """
    A handle was given where an individual of another kind is asked about.
    """

    handle: str
    """
    The handle given.
    """

    kind_name: str
    """
    The name of the kind of the individual the handle names.
    """

    accepted_kind_names: list[str]
    """
    The names of the kinds of individual that can be asked about.
    """

    def error_message(self) -> str:
        accepted = " or ".join(self.accepted_kind_names)
        return (
            f"{self.handle} names a {self.kind_name}, where the handle of a {accepted} "
            "is asked for"
        )

    def suggest_correction(self) -> str:
        accepted = " or ".join(self.accepted_kind_names)
        return f"give the handle of an individual of the kind {accepted}"


# %% container contents
@dataclass(kw_only=True)
class FillFractionOutOfRange(LLMReasonerError):
    """
    A container is said to be filled to a share of its capacity from which nothing can
    flow: empty or less, or more than full.
    """

    fill_fraction: float
    """
    The share of the container's capacity it was said to be filled to.
    """

    def error_message(self) -> str:
        return (
            f"no flow can be derived for a container filled to the fraction "
            f"{self.fill_fraction}"
        )

    def suggest_correction(self) -> str:
        return (
            "state a fill fraction above 0 and up to 1, which is filled to the "
            "container's lowest lip"
        )


# %% positions
@dataclass(kw_only=True)
class BodyWithoutCollisionShape(LLMReasonerError):
    """
    The position of a body was asked about that has no collision shape to lie anywhere
    with.
    """

    body_name: str
    """
    The name of the body.
    """

    def error_message(self) -> str:
        return f"the body {self.body_name} has no collision shape to locate it by"

    def suggest_correction(self) -> str:
        return "ask about the position of a body that has a collision shape"


# %% grasps
@dataclass(kw_only=True)
class GraspOfUnknownKind(LLMReasonerError):
    """
    A grasp placed on a thing by parameters is of no kind whose parameters are known.
    """

    grasp_type_name: str
    """
    The name of the type of the grasp.
    """

    def error_message(self) -> str:
        return (
            f"a grasp of the type {self.grasp_type_name} is of no known kind of grasp"
        )

    def suggest_correction(self) -> str:
        return "add the kind of grasp, with its parameters, to the kinds of grasp"


@dataclass(kw_only=True)
class GraspStrategyOfUnknownKind(LLMReasonerError):
    """
    A grasp strategy allows grasps of no kind whose parameters are known.
    """

    strategy_type_name: str
    """
    The name of the type of the strategy.
    """

    def error_message(self) -> str:
        return (
            f"a grasp strategy of the type {self.strategy_type_name} allows grasps of "
            "no known kind of grasp"
        )

    def suggest_correction(self) -> str:
        return "add the kind of grasp the strategy allows to the kinds of grasp"


@dataclass(kw_only=True)
class GraspNotKept(LLMReasonerError):
    """
    A grasp was asked about that the belief state keeps for no thing.
    """

    grasp_type_name: str
    """
    The name of the type of the grasp.
    """

    def error_message(self) -> str:
        return (
            f"a grasp of the type {self.grasp_type_name} was asked about that is kept "
            "for no thing of the believed world"
        )

    def suggest_correction(self) -> str:
        return "ask about a grasp the belief state gave out for a thing"


@dataclass(kw_only=True)
class GraspParametersOfAnotherKind(LLMReasonerError):
    """
    A grasp was proposed with parameters that are not those of the kind of grasp the
    thing is taken by.
    """

    grasp_kind_name: str
    """
    The name of the kind of grasp the thing is taken by.
    """

    missing_parameters: list[str]
    """
    The parameters of that kind no value was stated for.
    """

    foreign_parameters: list[str]
    """
    The parameters a value was stated for that are not of that kind.
    """

    def error_message(self) -> str:
        missing = ", ".join(self.missing_parameters) or "none"
        foreign = ", ".join(self.foreign_parameters) or "none"
        return (
            f"the thing is taken by a {self.grasp_kind_name}; of its parameters "
            f"{missing} got no value, and {foreign} are not parameters of it"
        )

    def suggest_correction(self) -> str:
        return (
            "ask for the grasp strategy of the thing, and state a value for exactly "
            "the parameters it names, or propose the grasp like one already placed"
        )


@dataclass(kw_only=True)
class ProposedGraspMissesTheThing(LLMReasonerError):
    """
    A grasp was proposed whose parameters place it where the thing has no surface.
    """

    graspable_name: str
    """
    The name of the thing the grasp was proposed for.
    """

    parameter_values: dict[str, float]
    """
    The values the grasp was proposed with, by parameter.
    """

    def error_message(self) -> str:
        stated = ", ".join(
            f"{parameter} {value}" for parameter, value in self.parameter_values.items()
        )
        return (
            f"a grasp with {stated} lies where {self.graspable_name} has no surface to "
            "take hold of"
        )

    def suggest_correction(self) -> str:
        return (
            "state values inside the thing: compare them with the ranges of its grasp "
            "strategy and with the values of a grasp already placed on it"
        )


@dataclass(kw_only=True)
class GripperWithoutTwoFingers(LLMReasonerError):
    """
    The fingertips of a gripper were asked about that does not close two fingers on what
    it grasps.
    """

    arm_handle: str
    """
    The handle of the arm the gripper is of.
    """

    def error_message(self) -> str:
        return (
            f"the gripper of {self.arm_handle} does not close two fingers on what it "
            "grasps, so it has no fingertips to measure"
        )

    def suggest_correction(self) -> str:
        return "name an arm whose gripper has two fingers"


@dataclass(kw_only=True)
class NothingSupportsTheBody(LLMReasonerError):
    """
    The edge of what supports a body was asked for, and the body rests on nothing.
    """

    body_name: str
    """
    The name of the body.
    """

    def error_message(self) -> str:
        return f"the body '{self.body_name}' rests on no body with collision shapes"

    def suggest_correction(self) -> str:
        return "ask about a thing that rests on something, such as a counter or a table"
