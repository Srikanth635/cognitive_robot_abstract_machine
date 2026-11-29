"""
The descriptors managing the fields that stand for ontology object properties.

What the ontology entails of a property's values holds as soon as a field is set or
read: the values of a sub-property are values of its super-properties, and a symmetric
property holds both ways.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from krrood.patterns.classproperty import classproperty
from krrood.patterns.dataclass_field_descriptor import DataclassFieldDescriptor
from typing_extensions import Any


# %% the descriptor
@dataclass(kw_only=True, eq=False)
class ObjectPropertyDescriptor(DataclassFieldDescriptor):
    """
    Manages the field standing for one ontology object property on a vocabulary class.

    A subclass stands for one property, and a subclass of that stands for one of its
    sub-properties.
    """

    domain: type
    """
    The vocabulary class declaring the managed field.
    """

    field_name: str
    """
    The name of the managed field.
    """

    @classproperty
    def is_symmetric(cls) -> bool:
        """
        Whether the property is symmetric, so a value's field holds the instance in
        turn.
        """
        return False

    def read(self, *, instance: Any) -> Any:
        stated = vars(instance)[self.field_name]
        if not isinstance(stated, list):
            return stated
        joined = list(stated)
        for value in self.specialised_values(instance=instance):
            if not any(value is held for held in joined):
                joined.append(value)
        return joined

    def write(self, *, instance: Any, value: Any) -> None:
        vars(instance)[self.field_name] = value
        if not self.is_symmetric:
            return
        for target in value if isinstance(value, list) else [value]:
            if target is not None:
                self._hold_in_turn(target=target, instance=instance)

    def sub_property_descriptors(
        self, *, owner: type
    ) -> list[ObjectPropertyDescriptor]:
        """
        :param owner: A class with this property's field.
        :return: The descriptors of the class's fields standing for this property's
            sub-properties, in the order the class declares the fields.
        """
        managing = [
            self.descriptor_managing(owner=owner, field_name=declared.name)
            for declared in fields(owner)
        ]
        return [
            descriptor
            for descriptor in managing
            if isinstance(descriptor, type(self)) and type(descriptor) is not type(self)
        ]

    def specialised_values(self, *, instance: Any) -> list[Any]:
        """
        :param instance: An instance of a class with this property's field.
        :return: The values of the instance's fields standing for this property's
            sub-properties.
        """
        values = []
        for descriptor in self.sub_property_descriptors(owner=type(instance)):
            held = descriptor.read(instance=instance)
            values.extend(held if isinstance(held, list) else [held])
        return [value for value in values if value is not None]

    @staticmethod
    def descriptor_managing(
        *, owner: type, field_name: str
    ) -> ObjectPropertyDescriptor | None:
        """
        :param owner: A vocabulary class.
        :param field_name: The name of one of its fields.
        :return: The descriptor managing the field on the class, or ``None`` when no
            descriptor manages it.
        """
        attribute = next(
            (
                vars(base)[field_name]
                for base in owner.__mro__
                if field_name in vars(base)
            ),
            None,
        )
        return attribute if isinstance(attribute, ObjectPropertyDescriptor) else None

    def _hold_in_turn(self, *, target: Any, instance: Any) -> None:
        """
        Makes the target's field for this symmetric property hold the instance.

        :param target: A value of the instance's field.
        :param instance: The instance whose field was set.
        """
        held = vars(target).get(self.field_name)
        if not isinstance(held, list):
            vars(target)[self.field_name] = instance
            return
        if not any(instance is entry for entry in held):
            held.append(instance)
