"""What was learned, kept with KRROOD's ORMatic, also next to a world of the semantic digital twin."""

import dataclasses
import enum
import itertools
import json
import pathlib
import runpy
import types
import typing

import pytest
import sqlalchemy
from krrood.entity_query_language.factories import entity, variable
from krrood.ormatic.data_access_objects.helper import (
    get_data_access_object_class,
    to_data_access_object,
)
from krrood.ormatic.eql_interface import eql_to_sql
from krrood.ormatic.utils import create_engine
from sqlalchemy.orm import Session

from kr_systems.knowledge_systems.frames import Beliefs, FrameGenerator, KnowledgeBase, household
from kr_systems.knowledge_systems.frames.knowledge.conflicts import (
    CONFLICTS,
    ContradictsPerson,
    DisputedFact,
    InconsistentReadings,
    SameFrame,
)
from kr_systems.knowledge_systems.frames.knowledge.evidence import Evidence, Source
from kr_systems.knowledge_systems.frames.knowledge.store import Store
from kr_systems.knowledge_systems.frames.knowledge.trust import Claim
from kr_systems.knowledge_systems.frames.digital_twin import AnnotationDescriber

ROOT = pathlib.Path(__file__).parents[4] / "kr_systems"
script = runpy.run_path(str(ROOT / "scripts" / "generate_orm.py"), run_name="__main__")  # as the tests of CRAM do it

from kr_systems.knowledge_systems.frames.digital_twin.orm.model import (  # noqa: E402
    COLUMNS,
    EvidenceMapping,
    SlotMapping,
    ValueColumns,
)
from kr_systems.knowledge_systems.frames.digital_twin.orm.ormatic_interface import StoreDAO  # noqa: E402
from kr_systems.knowledge_systems.frames.digital_twin.orm.saving import (  # noqa: E402
    create_tables,
    load_knowledge,
    save_knowledge,
)

DESCRIBER = AnnotationDescriber(other=household())
WORLD = json.loads((ROOT / "demos" / "frames" / "example_world.json").read_text())


@pytest.fixture
def engine():
    engine = create_engine("sqlite://", poolclass=sqlalchemy.StaticPool)
    create_tables(engine)
    return engine


@pytest.fixture(scope="module")
def knowledge():
    """One that has seen something of everything that it can keep."""
    knowledge = KnowledgeBase(describer=DESCRIBER)
    maker = FrameGenerator(knowledge=knowledge)
    for text in ("put the milk into the fridge", "the cup fell off the table", "set the table for 2 for breakfast"):
        maker.understand(text, Beliefs.from_data(WORLD))
    maker.learn()
    more = dict(kind="Cup", slot="width", context="here")
    knowledge.conflicts += [
        ContradictsPerson(**more, unit="mm", answer=80.0, seen=(90.0, 91.0)),
        InconsistentReadings(**more, seen=("red", True, 2.5)),
        DisputedFact(**more, said=False, objection="It is not so."),
        SameFrame(**more, other="Mug"),
    ]
    knowledge.claims["Cup"] = [Claim(slot="fragile", value=True, by="a model", passed=("one", "two"))]
    knowledge.evidence.append(Evidence(kind="Cup", slot="has_handle", value=False, source=Source.PERSON, context=None))
    knowledge.told["Cup"] = ("looks", "use")
    knowledge.aliases["Becher"] = "Cup"
    return knowledge


def everything(store: Store) -> dict:
    return store._packed()


def test_nothing_is_lost_on_the_way(knowledge, engine):
    with Session(engine) as session:
        save_knowledge(knowledge, session)
        session.commit()
    with Session(engine) as session:
        loaded = load_knowledge(session, DESCRIBER)
    assert everything(loaded) == everything(knowledge)
    assert [type(conflict) for conflict in loaded.conflicts] == [type(conflict) for conflict in knowledge.conflicts]
    assert loaded.conflicts == knowledge.conflicts and loaded.claims == knowledge.claims
    assert loaded.evidence == knowledge.evidence and loaded.learned_slots == knowledge.learned_slots


def test_every_field_that_is_saved_has_a_place():
    """ORMatic leaves out what it cannot store, and says nothing."""
    for kind in script["saved_classes"]():
        dao = get_data_access_object_class(kind)
        mapper = sqlalchemy.inspect(dao)
        places = {*mapper.columns.keys(), *mapper.relationships.keys()}
        fields = {f.name for f in dataclasses.fields(kind)}
        mapping = dao.original_class()
        if mapping is not kind:
            assert {f.name for f in dataclasses.fields(mapping)} <= places
            renamed = {"span", "is_part"} if mapping is SlotMapping else set()
            fields -= renamed | ({mapping.IS_CALLED} if issubclass(mapping, ValueColumns) else set())
        assert fields <= places, kind.__name__


def test_saving_again_replaces_what_was_there(knowledge, engine):
    counts = []
    for _ in range(3):
        with Session(engine) as session:
            save_knowledge(knowledge, session)
            session.commit()
            tables = sqlalchemy.inspect(engine).get_table_names()
            counts.append([session.scalar(sqlalchemy.text(f'SELECT count(*) FROM "{table}"')) for table in tables])
    assert counts[0] == counts[1] == counts[2]


def test_what_is_not_committed_did_not_happen(knowledge, engine):
    with Session(engine) as session:
        save_knowledge(knowledge, session)
        session.commit()
    with Session(engine) as session:
        save_knowledge(KnowledgeBase(describer=DESCRIBER), session)
    with Session(engine) as session:
        assert everything(load_knowledge(session, DESCRIBER)) == everything(knowledge)


def test_nothing_was_saved_yet(engine):
    with Session(engine) as session:
        assert not load_knowledge(session, DESCRIBER).learned_kinds


def test_a_query_is_answered_by_the_database(knowledge, engine):
    with Session(engine) as session:
        save_knowledge(knowledge, session)
        session.commit()
        seen = variable(EvidenceMapping, [])
        query = entity(seen).where(seen.slot == "has_handle", seen.truth == False)  # noqa: E712
        found = [(row.kind, row.source) for row in eql_to_sql(query, session).evaluate()]
    assert ("Cup", Source.PERSON) in found


@pytest.mark.parametrize("value", [2.5, 0.0, "", "red", True, False])
def test_a_value_keeps_its_type(value):
    evidence = Evidence(kind="Cup", slot="x", value=value)
    mapping = EvidenceMapping.from_domain_object(obj=evidence)
    assert sum(getattr(mapping, column) is not None for column in COLUMNS) == 1
    back = mapping.to_domain_object()
    assert back == evidence and type(back.value) is type(value)


def test_the_example_queries_agree(tmp_path):
    """ORMatic holds what was learned only, so it finds the same or less, and nothing else."""
    found = runpy.run_path(str(ROOT / "demos" / "frames" / "example_queries.py"))["answers"](tmp_path)
    assert len(found) == 5
    for question, (own, ormatic) in found.items():
        assert ormatic and set(ormatic) <= set(own), question
        assert len(ormatic) == len(set(ormatic)), question
    own, ormatic = found["What has a screw cap?"]
    assert ("JuiceCarton",) in own and ("JuiceCarton",) not in ormatic  # it inherits that


def test_our_own_database_moves_to_ormatic_and_back(knowledge, tmp_path):
    copy = runpy.run_path(str(ROOT / "scripts" / "copy_knowledge.py"))["copy_knowledge"]
    first, there, back = str(tmp_path / "first.db"), f"sqlite:///{tmp_path / 'cram.db'}", str(tmp_path / "back.db")
    knowledge.save(pathlib.Path(first))
    copy(first, there)
    copy(there, back)
    assert Store.read(pathlib.Path(back))[0] == Store.read(pathlib.Path(first))[0]
    for source, target, problem in ((first, there, FileExistsError), (there, back, FileExistsError)):
        with pytest.raises(problem):
            copy(source, target)
    with pytest.raises(FileNotFoundError):
        copy(f"sqlite:///{tmp_path / 'empty.db'}", str(tmp_path / "new.db"))


def filled(annotation: typing.Any, number: itertools.count) -> typing.Any:
    """Something of that type in which nothing is empty and no two things are the same."""
    if dataclasses.is_dataclass(annotation):
        hints = typing.get_type_hints(annotation)
        return annotation(**{f.name: filled(hints[f.name], number) for f in dataclasses.fields(annotation) if f.init})
    origin, arguments = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):  # each time another of its types
        choices = [argument for argument in arguments if argument is not types.NoneType]
        return filled(choices[next(number) % len(choices)], number)
    if origin is tuple and arguments[-1] is not Ellipsis:
        return tuple(filled(argument, number) for argument in arguments)
    if origin in (list, tuple):
        return origin(filled(arguments[0], number) for _ in range(3))
    if origin is dict:
        return {filled(arguments[0], number): filled(arguments[1], number) for _ in range(3)}
    if origin is typing.Literal:
        return arguments[0]
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return list(annotation)[-1]
    if annotation is bool:
        return next(number) % 2 == 0
    if annotation is typing.Any:
        return {"any": [next(number), None]}
    return annotation(next(number))


def test_whatever_can_be_saved_fits_into_ormatic(engine):
    """Every field of every section, also those that hardly ever hold anything, and those that are added one day."""
    number = itertools.count(1)
    hints = typing.get_type_hints(Store)
    sections = {f.name: filled(hints[f.name], number) for f in dataclasses.fields(Store) if f.name != "conflicts"}
    store = Store(**sections, conflicts=[filled(kind, number) for kind in CONFLICTS.values()])
    with Session(engine) as session:
        session.add(to_data_access_object(source_object=store))
        session.commit()
    with Session(engine) as session:
        back = session.scalars(sqlalchemy.select(StoreDAO)).one().from_data_access_object().in_its_types()
    for name in hints:
        assert repr(back[name]) == repr(getattr(store, name)), name  # since True == 1.0
