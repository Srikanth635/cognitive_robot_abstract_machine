"""
Writes ``orm/ormatic_interface.py`` of the frames: the tables that KRROOD's ORMatic makes of what is saved.  Run it again after a
saved class has changed; a test says when that is needed.
"""

import dataclasses
import os
import typing
from pathlib import Path

from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.ormatic.data_access_objects.alternative_mappings import AlternativeMapping
from krrood.ormatic.helper import OrmaticInterfaceInformation
from krrood.ormatic.ormatic import ORMatic
from krrood.utils import recursive_subclasses

import kr_systems.knowledge_systems.frames.digital_twin.orm.model as model
from kr_systems.knowledge_systems.frames.knowledge.conflicts import CONFLICTS
from kr_systems.knowledge_systems.frames.knowledge.store import Store

TARGET = Path(model.__file__).with_name("ormatic_interface.py")


def saved_classes() -> list[type]:
    """The store and every dataclass that can be in it."""
    found: list[type] = []

    def visit(annotation: typing.Any) -> None:
        if not dataclasses.is_dataclass(annotation):
            for argument in typing.get_args(annotation):
                visit(argument)
        elif annotation not in found:
            found.append(annotation)
            for inner in typing.get_type_hints(annotation).values():
                visit(inner)

    for kind in (Store, *CONFLICTS.values()):
        visit(kind)
    return sorted(found, key=lambda kind: kind.__name__, reverse=True)


def write_interface(target: Path) -> None:
    mappings = [m for m in recursive_subclasses(AlternativeMapping) if m.__module__ == model.__name__]
    ormatic = ORMatic(
        class_dependency_graph=ClassDiagram(classes=saved_classes()),
        interface_information=OrmaticInterfaceInformation(alternative_mappings=mappings),
    )
    ormatic.make_all_tables()
    unfinished = target.with_name(f"{target.stem}_{os.getpid()}.py")  # several tests may be at it at the same time
    try:
        with unfinished.open("w") as file:
            ormatic.to_sqlalchemy_file(file=file)
        unfinished.replace(target)
    finally:
        unfinished.unlink(missing_ok=True)


if __name__ == "__main__":
    write_interface(TARGET)
