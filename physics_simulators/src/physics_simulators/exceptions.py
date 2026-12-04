"""
What the simulators of this package refuse to do.
"""

from __future__ import annotations

from dataclasses import dataclass

# %% starting a simulator


@dataclass(kw_only=True)
class SteppedOnAnotherThreadError(RuntimeError):
    """
    Raised when a simulator that steps only on the thread that started it is started to
    step or draw on a thread of its own.
    """

    simulator_name: str
    """
    The name of the simulator.
    """

    def __post_init__(self) -> None:
        """
        Word the error's message from the simulator's name.
        """
        super().__init__(
            f"{self.simulator_name} steps and draws only on the thread that started it; "
            f"start it with simulate_in_thread=False and render_in_thread=False, and "
            f"step it from that thread."
        )


# %% reading a simulation


@dataclass(kw_only=True)
class ActuatorWithoutJointError(KeyError):
    """
    Raised when an actuator's length is asked for before the joint it drives has been
    named to the simulator.
    """

    actuator_name: str
    """
    The name of the actuator.
    """

    def __post_init__(self) -> None:
        """
        Word the error's message from the actuator's name.
        """
        super().__init__(
            f"no joint is bound to the actuator {self.actuator_name}; name every "
            f"actuator's joint with track_actuators before reading their lengths."
        )


@dataclass(kw_only=True)
class JointNotOnStageError(KeyError):
    """
    Raised when a joint is read or written by a path at which no articulation of the
    simulated stage has a joint.
    """

    joint_path: str
    """
    The path given for the joint.
    """

    def __post_init__(self) -> None:
        """
        Word the error's message from the path.
        """
        super().__init__(
            f"no articulation of the stage has a joint at {self.joint_path}."
        )


# %% writing to a simulation


@dataclass(kw_only=True)
class BodyNotTrackedError(KeyError):
    """
    Raised when a body is put somewhere before its prim has been named to the simulator.
    """

    body_path: str
    """
    The path given for the body.
    """

    def __post_init__(self) -> None:
        """
        Word the error's message from the path.
        """
        super().__init__(
            f"the body at {self.body_path} is not tracked; name it with track_bodies "
            f"before putting it somewhere."
        )
