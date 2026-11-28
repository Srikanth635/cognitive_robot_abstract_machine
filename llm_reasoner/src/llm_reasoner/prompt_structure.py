"""
The structure every prompt to a language model is written in: tagged sections, each
holding text or data, and rules each stated once under its own name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


# %% sections
@dataclass(frozen=True, kw_only=True)
class PromptBlock:
    """
    One tagged section of a prompt.
    """

    section: StrEnum
    """
    The section, which names the tag.
    """

    body: str
    """
    What the section holds.
    """

    attributes: dict[StrEnum, str] = field(default_factory=dict)
    """
    The attributes of the tag, such as the type a source belongs to.
    """

    def render(self) -> str:
        """
        :return: The section as its tag enclosing its body.
        """
        attributes = "".join(
            f' {name}="{value}"' for name, value in self.attributes.items()
        )
        return f"<{self.section}{attributes}>\n{self.body}\n</{self.section}>"


# %% prompts
@dataclass(frozen=True, kw_only=True)
class Prompt:
    """
    A prompt as the sections it is made of, kept apart until it is sent.
    """

    blocks: list[PromptBlock]
    """
    The sections, in the order a model reads them.
    """

    section_separator: str = "\n\n"
    """
    What separates two sections in the rendered text.
    """

    def render(self) -> str:
        """
        :return: The prompt as the text a model is sent.
        """
        return self.section_separator.join(block.render() for block in self.blocks)

    def followed_by(self, *, blocks: list[PromptBlock]) -> Prompt:
        """
        :param blocks: Sections to read after this prompt's own.
        :return: This prompt with those sections at its end.
        """
        return Prompt(
            blocks=[*self.blocks, *blocks], section_separator=self.section_separator
        )


# %% rules
@dataclass(frozen=True, kw_only=True)
class PromptRule:
    """
    One rule a model answers by.
    """

    name: StrEnum
    """
    What the rule governs.
    """

    text: str
    """
    The rule, as one instruction.
    """

    def render(self) -> str:
        """
        :return: The rule as one line of a rules section.
        """
        return f"- {self.name}: {self.text}"
