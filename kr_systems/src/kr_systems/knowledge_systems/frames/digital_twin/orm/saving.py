"""
What was learned, kept with KRROOD's ORMatic.  It goes into the tables of whatever database CRAM uses, next to the worlds of
the semantic digital twin, and is queried there like these.  The two other ways to keep it, one JSON file or one SQLite file,
need no CRAM and write only what is new, see :meth:`kr_systems.knowledge_systems.frames.KnowledgeBase.save`.
"""

from __future__ import annotations

import dataclasses

from krrood.ormatic.base import Base
from krrood.ormatic.data_access_objects.dao import DataAccessObject
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from sqlalchemy import Engine, inspect, select
from sqlalchemy.orm import Session

from kr_systems.knowledge_systems.frames import Describer, KnowledgeBase, Settings
from kr_systems.knowledge_systems.frames.knowledge.store import Store

try:
    from kr_systems.knowledge_systems.frames.digital_twin.orm.ormatic_interface import StoreDAO
except ModuleNotFoundError as error:
    raise ImportError("The tables are not there yet. Run scripts/generate_orm.py once to have them made.") from error


def create_tables(engine: Engine) -> None:
    """Those that are missing.  The engine has to be one of ``krrood.ormatic.utils.create_engine``."""
    Base.metadata.create_all(engine)


def save_knowledge(knowledge: KnowledgeBase, session: Session) -> None:
    """Put everything that was learned in the place of what was saved before.  It counts once the session is committed."""
    before = session.scalars(select(StoreDAO)).all()
    learned = Store(**{f.name: getattr(knowledge, f.name) for f in dataclasses.fields(Store)})
    session.add(to_data_access_object(source_object=learned))
    session.flush()
    for old in before:
        _remove(old, session)


def load_knowledge(session: Session, describer: Describer, settings: Settings | None = None) -> KnowledgeBase:
    """
    What was saved last, or an empty knowledge base if nothing was.
    """
    saved = session.scalars(select(StoreDAO).order_by(StoreDAO.database_id.desc()).limit(1)).first()
    fields = saved.from_data_access_object().in_its_types() if saved else {}
    return KnowledgeBase.of(fields, describer, settings)


def _remove(record: DataAccessObject, session: Session) -> None:
    """A saved record with all that belongs to it.  Nothing else refers to any of that."""
    found, open_ones = {record}, [record]
    while open_ones:
        each = open_ones.pop()
        for relationship in inspect(type(each)).relationships:
            value = getattr(each, relationship.key)
            for part in value if isinstance(value, list) else [value]:
                if part is not None and part not in found:
                    found.add(part)
                    open_ones.append(part)
    for each in found:
        session.delete(each)
