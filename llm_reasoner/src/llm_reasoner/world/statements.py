"""
What the scene states about its individuals beyond what the world model holds, such as
the material a container holds and how full it is.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty
from typing_extensions import Any

from llm_reasoner.world.exceptions import ContentsStatedTwice, FillShareOutOfRange


# %% contents of a container
@dataclass(kw_only=True)
class ContainedMaterial:
    """
    The statement that a container holds a material, filled to a share of its capacity.
    """

    about: Any
    """
    The container, an individual of the world.
    """

    material: str
    """
    The material held, named as a person would name it, such as ``water``.
    """

    fill_share: float
    """
    How full the container is, from 0 for empty to 1 for filled to its capacity.
    """

    def __post_init__(self) -> None:
        """
        :raises FillShareOutOfRange: When the fill share is not between 0 and 1.
        """
        if not 0.0 <= self.fill_share <= 1.0:
            raise FillShareOutOfRange(fill_share=self.fill_share)


# %% statements of a scene
@dataclass(kw_only=True)
class SceneStatements:
    """
    Everything the scene states about its individuals, each container's contents at most
    once.
    """

    contents: list[ContainedMaterial] = field(default_factory=list)
    """
    What the containers of the scene hold.
    """

    def __post_init__(self) -> None:
        """
        :raises ContentsStatedTwice: When the contents of one container are stated more
            than once.
        """
        statements_by_container: dict[int, list[ContainedMaterial]] = defaultdict(list)
        for statement in self.contents:
            statements_by_container[id(statement.about)].append(statement)
        for statements in statements_by_container.values():
            if len(statements) > 1:
                raise ContentsStatedTwice(statements=statements)

    @classproperty
    def contents_method(cls) -> str:
        """
        How the contents of a container are given, in a sentence.
        """
        return "the contents the scene states the container holds"

    def stated_contents(self, *, individual: Any) -> ContainedMaterial | None:
        """
        :param individual: An individual of the world.
        :return: What the scene states the individual holds, ``None`` when it states
            nothing.
        """
        return next(
            (statement for statement in self.contents if statement.about is individual),
            None,
        )
