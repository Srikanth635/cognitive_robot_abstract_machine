"""
The loads of holding a filled container: the force that holds it by friction and the
torque its weight puts on the wrist.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.evidence.units import Unit


# %% how a container is held
@dataclass(frozen=True, kw_only=True)
class HoldingConvention:
    """
    How the agent is taken to hold a container, which the loads of holding are computed
    for.
    """

    contact_count: int
    """
    How many contacts of the gripper hold the container by friction.
    """

    wrist_distance: float
    """
    How far the centre of the held container is from the wrist, in metres.
    """


@dataclass(frozen=True, kw_only=True)
class HeldContainer:
    """
    A container held with what it holds, of what its weight is made of.
    """

    empty_mass: float
    """
    The mass of the container without what it holds, in kilograms.
    """

    fill_volume: float
    """
    How much the container holds, in cubic metres.
    """

    material_density: float
    """
    The density of what the container holds, in kilograms per cubic metre.
    """

    @property
    def mass(self) -> float:
        """
        The mass of the container with what it holds, in kilograms.
        """
        return self.empty_mass + self.fill_volume * self.material_density

    @property
    def weight_terms(self) -> str:
        """
        What the mass is made of, with the values it was computed from, in words.
        """
        return (
            f"its empty mass {self.empty_mass} kg plus its fill {self.fill_volume} m3 "
            f"times the material's density {self.material_density} kg/m3"
        )


# %% the loads
@dataclass(kw_only=True)
class HoldingLoads:
    """
    The loads of holding a filled container as the agent holds it, each graded *Derived*
    with the values it was computed from.
    """

    holding: HoldingConvention
    """
    How the agent holds the container.
    """

    gravitational_acceleration: float
    """
    The acceleration of gravity, in metres per second squared.
    """

    def weight(self, *, held: HeldContainer) -> float:
        """
        :return: The weight of the held container, in newtons.
        """
        return held.mass * self.gravitational_acceleration

    def grip_force(self, *, held: HeldContainer, friction: float) -> GradedValue[float]:
        """
        :param held: The container held.
        :param friction: The friction of the contacts holding the container.
        :return: The smallest force per contact whose friction carries the weight of
            the held container, in newtons.
        """
        contacts = self.holding.contact_count
        return GradedValue(
            value=self.weight(held=held) / (contacts * friction),
            unit=Unit.NEWTON,
            grade=EvidenceGrade.DERIVED,
            setup=ValueSetup(
                method=f"the weight of the held container ({held.weight_terms}, times "
                f"{self.gravitational_acceleration} m/s2), divided by {contacts} "
                f"contacts and the contact friction {friction}"
            ),
        )

    def wrist_torque(self, *, held: HeldContainer) -> GradedValue[float]:
        """
        :param held: The container held.
        :return: The torque the weight of the held container puts on the wrist when it
            acts at the full distance from it, in newton metres; the torque at any tilt
            stays below it.
        """
        distance = self.holding.wrist_distance
        return GradedValue(
            value=self.weight(held=held) * distance,
            unit=Unit.NEWTON_METRE,
            grade=EvidenceGrade.DERIVED,
            setup=ValueSetup(
                method=f"the weight of the held container ({held.weight_terms}, times "
                f"{self.gravitational_acceleration} m/s2), acting {distance} m from "
                "the wrist; an upper bound of the torque at any tilt"
            ),
        )
