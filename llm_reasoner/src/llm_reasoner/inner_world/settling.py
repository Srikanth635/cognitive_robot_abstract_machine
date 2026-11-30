"""
What moves in the mirror while nothing is commanded: a door swinging open or an object
falling shows a world physics does not hold as it is believed to be.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from llm_reasoner.inner_world.mirror import PhysicsMirror


# %% what moved
@dataclass(frozen=True, kw_only=True)
class UncommandedMotion:
    """
    A degree of freedom that moved while nothing was commanded.
    """

    degree_of_freedom_name: str
    """
    The name of the degree of freedom.
    """

    displacement: float
    """
    How far it moved, in its own unit: metres, radians or quaternion components.
    """


# %% the check
@dataclass(frozen=True, kw_only=True)
class SettlingCheck:
    """
    Lets a hypothetical world of the mirror run with nothing commanded, to see what
    moves on its own.
    """

    duration: float = 1.0
    """
    How many seconds the world runs.
    """

    tolerance: float = 1e-3
    """
    How far a degree of freedom may move, in its own unit, and still count as at rest.
    """

    def report_uncommanded_motion(self, *, mirror: PhysicsMirror) -> SettlingReport:
        """
        :param mirror: The mirror, in the state to check.
        :return: Every degree of freedom further than the tolerance from where it
            started once the world has run, in the order of the world's degrees of
            freedom.
        """
        with mirror.hypothetical_world() as hypothetical:
            world = hypothetical.world
            started_at = {
                degree_of_freedom.id: world.state[degree_of_freedom.id].position
                for degree_of_freedom in world.degrees_of_freedom
            }
            hypothetical.simulation.step_simulation(timedelta(seconds=self.duration))
            displacements = {
                str(degree_of_freedom.name): abs(
                    float(
                        world.state[degree_of_freedom.id].position
                        - started_at[degree_of_freedom.id]
                    )
                )
                for degree_of_freedom in world.degrees_of_freedom
            }
        return SettlingReport(
            check=self,
            uncommanded_motions=[
                UncommandedMotion(
                    degree_of_freedom_name=name, displacement=displacement
                )
                for name, displacement in displacements.items()
                if displacement > self.tolerance
            ],
        )


# %% the report
@dataclass(frozen=True, kw_only=True)
class SettlingReport:
    """
    What moved in the mirror while nothing was commanded.
    """

    check: SettlingCheck
    """
    The check the report was made with.
    """

    uncommanded_motions: list[UncommandedMotion] = field(default_factory=list)
    """
    The degrees of freedom that moved further than the check's tolerance.
    """
