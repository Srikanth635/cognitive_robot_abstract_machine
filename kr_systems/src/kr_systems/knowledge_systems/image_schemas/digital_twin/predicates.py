"""
Whether an image schema holds in the world now, inside of a query.  What is not so yet, although the milk can only come out of the fridge if it is::

    needed = variable(ImageSchema, coming_out.conditions)
    entity(needed).where(HoldsNow(schema=needed) == False)
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from kr_systems import NOT_KNOWN, YesOrNo

from kr_systems.knowledge_systems.image_schemas import ImageSchema

from kr_systems.knowledge_systems.image_schemas.digital_twin.looking import WorldLooks


@dataclass(kw_only=True, eq=False)
class HoldsNow(YesOrNo):
    """Whether an image schema holds in the world as it is now.  ``== None`` finds those of which the world says nothing, such as all movements."""

    about: typing.ClassVar[str] = "schema"
    schema: ImageSchema

    @property
    def said(self) -> typing.Any:
        holds = WorldLooks()(self.schema)
        return NOT_KNOWN if holds is None else holds
