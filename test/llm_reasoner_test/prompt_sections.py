"""
Reading the tagged sections of a prompt back, so that tests assert on what a prompt
holds rather than on its wording.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum

from krrood.patterns.classproperty import classproperty
from typing_extensions import Any

from llm_reasoner.resolver.prompt_format import PromptSection, SlotKey


# %% the parts of a tagged section
class SectionPart(StrEnum):
    """
    The parts of a tagged section a rendered prompt is read back into.
    """

    TAG = "tag"
    """
    The tag naming the section.
    """

    BODY = "body"
    """
    What the section holds.
    """


# %% a rendered prompt
@dataclass(frozen=True, kw_only=True)
class RenderedPrompt:
    """
    A prompt as the text a model is sent, read back into its sections.
    """

    text: str
    """
    The rendered prompt.
    """

    @classproperty
    def tagged_section(cls) -> re.Pattern[str]:
        """
        Matches one tagged section of a prompt: its tag, the tag's attributes and its
        body.
        """
        return re.compile(
            rf"<(?P<{SectionPart.TAG}>\w+)[^>\n]*>\n"
            rf"(?P<{SectionPart.BODY}>.*?)\n</(?P={SectionPart.TAG})>",
            re.DOTALL,
        )

    def bodies(self, *, section: PromptSection) -> list[str]:
        """
        :return: The bodies of every section of the prompt with that tag, in order.
        """
        return [
            found[SectionPart.BODY]
            for found in self.tagged_section.finditer(self.text)
            if found[SectionPart.TAG] == section
        ]

    def data(self, *, section: PromptSection) -> Any:
        """
        :return: The JSON data the one section of the prompt with that tag holds.
        """
        (body,) = self.bodies(section=section)
        return json.loads(body)

    def text_outside_sections(self) -> str:
        """
        :return: Whatever the prompt holds outside its tagged sections, blank space
            dropped.
        """
        return self.tagged_section.sub("", self.text).strip()

    def slot_entry(self, *, path: str) -> dict[str, Any]:
        """
        :return: The entry of the slot with that path in the prompt's slots section.
        """
        (entry,) = [
            entry
            for entry in self.data(section=PromptSection.SLOTS)
            if entry[SlotKey.PATH] == path
        ]
        return entry
