"""
What the systems need to know of an action of Coraplex to be asked about it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from kr_systems.cram_interface.actions import Action
from kr_systems.cram_interface.robots import Arm
from kr_systems.cram_interface.things import HasRootBody
from kr_systems.cram_interface.world import Body
from kr_systems.knowledge_systems.image_schemas.actions import action_called
from kr_systems import Happening
from krrood.entity_query_language.query.match import Match
from krrood_spatial_math.spatial_types import Pose3Dimensional
from kr_systems.knowledge_systems.frames.coraplex.correspondence import steps_of
from kr_systems.knowledge_systems.properties.actions import Action as ActionOfProperties
from kr_systems.knowledge_systems.properties.actions import action_with
from typing_extensions import Iterable, Mapping, Sequence
from kr_systems.careful_execution.what_happens import BOOK

from kr_systems.coordinator import Source
from kr_systems.coordinator.cram.action.describing import field_type, summary


@dataclass(kw_only=True)
class GivenWithStep:
    """
    What is given with a step for the experts.

    The coordinator does not look into it.
    """

    designator: Match
    """
    The action, with what is open left open.
    """

    action: type[Action]
    """
    The class of the action.
    """

    things: Mapping[str, HasRootBody]
    """
    All that is decided already, by the field.

    The first is what the action is about.
    """

    open_field: str | None
    """
    The field that is not decided, if any.
    """

    is_a_place: bool
    """
    Whether that says where something goes, and not which other thing is used.
    """

    is_a_grasp: bool = False
    """
    Whether it is open how the thing is held.

    What a system says of picking up in general then holds for every way of holding it.
    """

    told: Mapping[str, str]
    """
    What the plan knows besides, by role.
    """

    around: Sequence[HasRootBody]
    """
    What else stands there.
    """

    beside_the_places: Sequence[HasRootBody] = ()
    """
    What stands near the places that it can go to, as long as none of them is chosen.

    Only what works out bounds hears of it.
    """

    held_meanwhile: Sequence[HasRootBody] = ()
    """
    What other hands hold while this is done.
    """

    arm: Arm
    """
    The arm that does it.
    """

    source: Source
    """
    What the run will be able to show.
    """

    @property
    def thing(self) -> HasRootBody:
        """
        What the action is about.
        """
        return next(iter(self.things.values()))

    @property
    def happens(self) -> frozenset[Happening]:
        """
        What happens to the thing in the action.
        """
        return BOOK.to(self.action, next(iter(self.things)))

    @property
    def thing_name(self) -> str:
        """
        The name of the thing.
        """
        return self.thing.root.name.name

    @property
    def kind_of_thing(self) -> str:
        """
        The class of the thing.
        """
        return type(self.thing).__name__

    @property
    def action_name(self) -> str:
        """
        The name of the action if the systems know it, and otherwise what CRAM says that
        it does.
        """
        name = self.action.__name__
        return summary(self.action) if action_called(name) is None else name

    def roles(self, *, allowed: Iterable[str] | None = None) -> dict[str, str]:
        """
        What is not chosen yet is called by what it is for.

        :param allowed: The only roles that a system knows for this action.
        :return: Who takes part, by the names of the roles that Flanagan, the image
            schemas and the causes share.
        """
        found = {"hand": "the hand", "object": self.thing_name}
        if self.open_field is None:
            found["support"] = "what it stands on"
        elif self.is_a_place:
            known = action_called(self.action)
            is_taken_from_elsewhere = known is not None and "other support" in known.roles
            if is_taken_from_elsewhere:
                found["support"] = "what it stands on"
            found["other support" if is_taken_from_elsewhere else "support"] = (
                "what it is put on"
            )
        else:
            role = "goal" if self._is_a_body(field_name=self.open_field) else "tool"
            field_words = self.open_field.replace("_", " ")
            found[role] = f"what is chosen as {field_words}"
        if "substance" in self.told:
            found["contents"] = self.told["substance"]
        if allowed is None:
            return found
        return {role: each for role, each in found.items() if role in {*allowed}}

    def role_of_field(self, *, field_name: str) -> str:
        """
        The frames have a list of them for the actions that they know.

        :return: What a field of Coraplex is called by the frames and the properties,
            which have the same roles.
        """
        for translation in steps_of(self.action.__name__):
            for role, place in translation.roles.items():
                if place.path == field_name:
                    return role
        if field_name == next(iter(self.things)):
            return "target"
        if self.is_a_place:
            return "destination"
        return field_name if self._is_a_body(field_name=field_name) else "tool"

    @functools.cached_property
    def action_for_properties(self) -> ActionOfProperties:
        """
        The properties know some actions, with what each part in them asks for. For all
        others, what can go wrong follows from what happens to the things.
        """
        happens = {
            name: happenings
            for name, happenings in BOOK.of(self.action).items()
            if "." not in name
        }
        names = (*self.things, *([self.open_field] if self.open_field else []))
        parts = {name: happens.get(name, frozenset()) for name in names}
        return action_with(self.action.__name__, happens | parts)

    def role_in_properties(self, *, field_name: str) -> str:
        """
        :return: What a field of Coraplex is called by the properties: for an action
            that they know the role to which the same happens, and otherwise the field.
        """
        action = self.action_for_properties
        if action.is_only_known_by_what_happens:
            return field_name
        said = self.role_of_field(field_name=field_name)
        roles = {each.name for each in action.roles}
        if steps_of(self.action.__name__) and said in roles:
            return said
        happens = BOOK.to(self.action, field_name)
        fitting = [each for each in action.roles if happens and each.undergoes == happens]
        return fitting[0].name if fitting else said

    def _is_a_body(self, *, field_name: str) -> bool:
        """
        :return: Whether a field asks for a body, and not for a thing of some sort.
        """
        return field_type(self.action, field_name) is Body


def is_place_field(action: type[Action], field_name: str | None) -> bool:
    """
    :return: Whether a field of an action says where something goes.
    """
    return field_name is not None and field_type(action, field_name) is Pose3Dimensional
