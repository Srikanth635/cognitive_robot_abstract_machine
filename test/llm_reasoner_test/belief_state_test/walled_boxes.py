"""
Containers of known shape built from flat walls, for the tests that measure a container
from its mesh.
"""

from __future__ import annotations

from dataclasses import dataclass

import trimesh


# %% boxes
@dataclass(kw_only=True)
class WalledBox:
    """
    A cube centred at the origin whose floor and four walls are slabs; its +z is up.
    """

    side: float = 0.1
    """
    The length of the cube's sides, in metres, measured to the middle of its walls.
    """

    wall_thickness: float = 0.01
    """
    The thickness of the floor and the walls, in metres.
    """

    @property
    def inner_width(self) -> float:
        """
        The distance between the inner faces of two opposite walls, in metres.
        """
        return self.side - self.wall_thickness

    @property
    def inner_height(self) -> float:
        """
        The height of the walls above the floor's top face, in metres.
        """
        return self.side - self.wall_thickness / 2

    @staticmethod
    def wall(*, extents: list[float], centre: list[float]) -> trimesh.Trimesh:
        """
        :return: A slab of the extents centred at the position.
        """
        return trimesh.creation.box(
            extents=extents,
            transform=trimesh.transformations.translation_matrix(centre),
        )

    def open_box(self) -> trimesh.Trimesh:
        """
        :return: The floor and four walls with no top: open along +z.
        """
        half, thickness = self.side / 2, self.wall_thickness
        return trimesh.util.concatenate(
            [
                self.wall(
                    extents=[self.side, self.side, thickness], centre=[0, 0, -half]
                ),
                self.wall(
                    extents=[thickness, self.side, self.side], centre=[-half, 0, 0]
                ),
                self.wall(
                    extents=[thickness, self.side, self.side], centre=[half, 0, 0]
                ),
                self.wall(
                    extents=[self.side, thickness, self.side], centre=[0, -half, 0]
                ),
                self.wall(
                    extents=[self.side, thickness, self.side], centre=[0, half, 0]
                ),
            ]
        )

    def closed_box(self) -> trimesh.Trimesh:
        """
        :return: The open box with a lid on top.
        """
        lid = self.wall(
            extents=[self.side, self.side, self.wall_thickness],
            centre=[0, 0, self.side / 2],
        )
        return trimesh.util.concatenate([self.open_box(), lid])


@dataclass(kw_only=True)
class LowLippedBox(WalledBox):
    """
    The walled box with its +x wall ending lower than the others, a handle loop on its
    -x side and a foot ring under its floor: a container that spills over one side
    first.
    """

    lip_drop: float = 0.03
    """
    How much lower the +x wall ends than the other walls, in metres.
    """

    handle_reach: float = 0.03
    """
    How far the handle loop stands out from the -x wall, in metres.
    """

    foot_height: float = 0.01
    """
    How far the foot ring reaches below the floor, in metres.
    """

    @property
    def lowest_lip_height(self) -> float:
        """
        The height of the +x wall above the floor's top face, in metres.
        """
        return self.inner_height - self.lip_drop

    def container(self) -> trimesh.Trimesh:
        """
        :return: The floor, the walls with the lowered one, the handle and the foot ring.
        """
        half, thickness = self.side / 2, self.wall_thickness
        low_wall_height = self.side - self.lip_drop
        handle_x = -half - self.handle_reach
        arm_x = -half - self.handle_reach / 2
        foot_z = -half - thickness / 2 - self.foot_height / 2
        slabs = [
            ([self.side, self.side, thickness], [0, 0, -half]),
            ([thickness, self.side, self.side], [-half, 0, 0]),
            (
                [thickness, self.side, low_wall_height],
                [half, 0, -half + low_wall_height / 2],
            ),
            ([self.side, thickness, self.side], [0, -half, 0]),
            ([self.side, thickness, self.side], [0, half, 0]),
            ([self.handle_reach, thickness, thickness], [arm_x, 0, half / 2]),
            ([self.handle_reach, thickness, thickness], [arm_x, 0, -half / 2]),
            ([thickness, thickness, half + thickness], [handle_x, 0, 0]),
            ([self.side, thickness, self.foot_height], [0, -half, foot_z]),
            ([self.side, thickness, self.foot_height], [0, half, foot_z]),
            ([thickness, self.side, self.foot_height], [-half, 0, foot_z]),
            ([thickness, self.side, self.foot_height], [half, 0, foot_z]),
        ]
        return trimesh.util.concatenate(
            [self.wall(extents=extents, centre=centre) for extents, centre in slabs]
        )
