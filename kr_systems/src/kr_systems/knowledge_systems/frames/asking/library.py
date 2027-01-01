"""Taking in everything that is written down for households, and laying it out frame by frame or slot by slot."""

from __future__ import annotations

from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.comparing import Peers
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer
from kr_systems.knowledge_systems.frames.writing.library import household
from kr_systems.knowledge_systems.frames.asking.known import KnownFrame, KnownSlot
from kr_systems.knowledge_systems.frames.asking.laying_out import lay_out


def known_frames(knowledge: KnowledgeBase, context: str | None = None) -> list[KnownFrame]:
    """
    Every frame that is known so far.  Those that are only in the library come in when they are first needed, or all at
    once with :func:`learn_library`.

    :param context: the home whose own experience counts as well.
    """
    return list(lay_out(knowledge, context, household()).frames.values())


def known_slots(knowledge: KnowledgeBase, context: str | None = None) -> list[KnownSlot]:
    return [slot for frame in known_frames(knowledge, context) for slot in frame.slots]


def learn_library(knowledge: KnowledgeBase, describer: Describer | None = None) -> None:
    """
    Take in everything that was written down for households, by people or by a language model before, without asking one
    for anything now.

    :param describer: who describes things meanwhile, or None for the library alone.
    """
    usual, library = knowledge.describer, household()
    knowledge.describer = describer or library
    knowledge.peers = Peers(knowledge)
    try:
        for name in library.kind_names:
            above = name
            while above and not knowledge.knows(above):
                above = knowledge.describer.parent_of(above)
            if above:
                knowledge.kind_or_new(name, knowledge.kind(above))
        for name in library.written_actions:
            knowledge.action_or_new(name)
        for kind in knowledge.kinds:  # what else is written down about those that have a class of their own
            known = knowledge.slots(kind)
            more = [t for t in library.describe_background(knowledge, kind.__name__) if t.name not in known]
            knowledge.learn_background(kind.__name__, more, library.origin)
    finally:
        knowledge.describer, knowledge.peers = usual, None
