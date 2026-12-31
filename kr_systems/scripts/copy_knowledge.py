"""
Copies what was learned from our own database into that of ORMatic, or back::

    python scripts/copy_knowledge.py learned.db sqlite:///cram.db
    python scripts/copy_knowledge.py sqlite:///cram.db learned.db

What has ``://`` in it is the address of a database of ORMatic, and anything else is a file of ours.  Nothing is overwritten.
"""

import argparse
from pathlib import Path

from krrood.ormatic.utils import create_engine
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

from kr_systems.knowledge_systems.frames import KnowledgeBase, household
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber
from kr_systems.knowledge_systems.frames.digital_twin.orm.ormatic_interface import StoreDAO
from kr_systems.knowledge_systems.frames.digital_twin.orm.saving import create_tables, load_knowledge, save_knowledge


def copy_knowledge(source: str, target: str) -> None:
    """
    :raises FileNotFoundError: if there is nothing at the source.
    :raises FileExistsError: if something was saved at the target already.
    """
    if not holds_knowledge(source):
        raise FileNotFoundError(f"Nothing was saved in {source}.")
    if holds_knowledge(target):
        raise FileExistsError(f"Something was saved in {target} already.")
    write(read(source), target)


def is_address(place: str) -> bool:
    return "://" in place


def holds_knowledge(place: str) -> bool:
    if not is_address(place):
        return Path(place).exists()
    engine = create_engine(place)
    if not inspect(engine).has_table(StoreDAO.__tablename__):
        return False
    with Session(engine) as session:
        return session.scalars(select(StoreDAO.database_id).limit(1)).first() is not None


def read(place: str) -> KnowledgeBase:
    describer = AnnotationDescriber(other=household())
    if not is_address(place):
        return KnowledgeBase.load(Path(place), describer=describer)
    with Session(create_engine(place)) as session:
        return load_knowledge(session, describer)


def write(knowledge: KnowledgeBase, place: str) -> None:
    if not is_address(place):
        return knowledge.save(Path(place))
    engine = create_engine(place)
    create_tables(engine)
    with Session(engine) as session:
        save_knowledge(knowledge, session)
        session.commit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("target")
    given = parser.parse_args()
    copy_knowledge(given.source, given.target)
