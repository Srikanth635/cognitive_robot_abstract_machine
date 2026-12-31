"""
The same questions in KRROOD's entity query language, once to our own database and once to that of ORMatic::

    python generate_orm.py  # once
    python example_queries.py

Our own database is loaded first, and the query then runs in Python over whole frames, with what they inherit.  ORMatic turns
the query into SQL, and the database answers it from the records of what was learned, without what these inherit.
"""

import pathlib
import tempfile
import typing

from krrood.entity_query_language.factories import contains, set_of, variable
from krrood.ormatic.eql_interface import eql_to_sql
from krrood.ormatic.utils import create_engine
from sqlalchemy.orm import Session

from kr_systems.knowledge_systems.frames import KnowledgeBase, household
from kr_systems.knowledge_systems.frames.frame_classes.generated import ActionDescription
from kr_systems.knowledge_systems.frames.knowledge.descriptions import Description
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence
from kr_systems.knowledge_systems.frames.digital_twin import (
    AnnotationDescriber,
    KnownFrame,
    KnownSlot,
    known_frames,
    known_slots,
    learn_library,
)
from kr_systems.knowledge_systems.frames.digital_twin.orm.model import EvidenceMapping
from kr_systems.knowledge_systems.frames.digital_twin.orm.saving import create_tables, save_knowledge

DESCRIBER = AnnotationDescriber(other=household())


def own_queries(knowledge: KnowledgeBase) -> dict:
    """The frames as they are meant, with what they inherit."""
    frame = variable(KnownFrame, known_frames(knowledge))
    slot = variable(KnownSlot, known_slots(knowledge))
    seen = variable(Evidence, knowledge.evidence)
    return {
        "What is a vessel?": set_of(frame.name).where(contains(frame.lineage, "Vessel")),
        "What weighs less than 0.1 kg?": set_of(slot.frame.name, slot.typical).where(
            slot.name == "weight",
            slot.typical != None,
            slot.typical < 0.1,  # noqa: E711
        ),
        "What has a screw cap?": set_of(slot.frame.name).where(slot.typical == "ScrewCap"),
        "What is a sponge used for?": set_of(slot.frame.name).where(slot.name == "tool", slot.typical == "Sponge"),
        "What was seen that is less than 100 mm wide?": set_of(seen.kind, seen.value).where(
            seen.slot == "width", seen.value < 100
        ),
    }


def ormatic_queries() -> dict:
    """The records of what was learned.  A list is followed with ``.target``, and the name of a default is ``key_1``."""
    thing = variable(Description, [])  # no values: they are in the database
    action = variable(ActionDescription, [])
    seen = variable(EvidenceMapping, [])
    return {
        "What is a vessel?": set_of(thing.name).where(thing.parent == "Vessel"),
        "What weighs less than 0.1 kg?": set_of(thing.name, thing.defaults.target.number).where(
            thing.defaults.key_1 == "weight", thing.defaults.target.number < 0.1
        ),
        "What has a screw cap?": set_of(thing.name).where(thing.parts.target.kind == "ScrewCap"),
        "What is a sponge used for?": set_of(action.name).where(
            action.roles.target.name == "tool", action.roles.target.typical == "Sponge"
        ),
        "What was seen that is less than 100 mm wide?": set_of(seen.kind, seen.number).where(
            seen.slot == "width", seen.number < 100
        ),
    }


def answers(folder: pathlib.Path) -> dict[str, tuple[list, list]]:
    """What both say to each question, after everything was saved in the folder and read from there."""
    learned = KnowledgeBase(describer=DESCRIBER)
    learn_library(learned)
    learned.evidence += [
        Evidence(kind="MilkCarton", slot="width", value=70.0),
        Evidence(kind="Bowl", slot="width", value=155.0),
    ]
    learned.save(folder / "own.db")
    engine = create_engine(f"sqlite:///{folder / 'ormatic.db'}")
    create_tables(engine)
    with Session(engine) as session:
        save_knowledge(learned, session)
        session.commit()
        own = own_queries(KnowledgeBase.load(folder / "own.db", describer=DESCRIBER))
        ormatic = ormatic_queries()
        return {
            question: (rows(own[question].evaluate()), rows(eql_to_sql(ormatic[question], session).evaluate()))
            for question in own
        }


def rows(found: typing.Iterable) -> list[tuple]:
    return [tuple(row.values()) for row in found]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        for question, (own, ormatic) in answers(pathlib.Path(folder)).items():
            print(f"\n{question}")
            print(f"  our own database, {len(own)}: {own}")
            print(f"  ORMatic, {len(ormatic)}: {ormatic}")
