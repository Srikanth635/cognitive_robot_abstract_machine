import sqlite3

import pytest

from kr_systems.knowledge_systems.frames import KnowledgeBase, Library
from kr_systems.knowledge_systems.frames.boundary.database import read_database
from kr_systems.knowledge_systems.frames.frame_classes.entities import Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FileError
from kr_systems.knowledge_systems.frames.knowledge.store import Store


def grown(*kinds):
    knowledge = KnowledgeBase(describer=Library())
    for kind in kinds:
        knowledge.kind_or_new(kind, Item)
    return knowledge


@pytest.mark.parametrize("name", ["learned.json", "learned.db", "learned.sqlite"])
def test_what_was_learned_comes_back_the_same(tmp_path, name):
    knowledge = grown("Mug", "Tomato", "Broom")
    knowledge.action_or_new("Slicing")
    knowledge.save(tmp_path / name)
    again = KnowledgeBase.load(tmp_path / name, Library())
    assert again._packed() == knowledge._packed()
    assert list(again.learned_kinds) == list(knowledge.learned_kinds)


def test_one_kind_of_file_can_be_turned_into_the_other(tmp_path):
    grown("Mug").save(tmp_path / "a.json")
    KnowledgeBase.load(tmp_path / "a.json", Library()).save(tmp_path / "b.db")
    assert Store.read(tmp_path / "a.json")[0] == Store.read(tmp_path / "b.db")[0]


def test_a_database_only_writes_what_is_new(tmp_path):
    path = tmp_path / "learned.db"
    knowledge = grown("Mug", "Tomato")
    knowledge.save(path)
    changes = []
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE written (section, name);"
        "CREATE TRIGGER seen AFTER INSERT ON records BEGIN INSERT INTO written VALUES (new.section, new.name); END;"
    )
    knowledge.kind_or_new("Broom", Item)
    knowledge.save(path)
    changes = connection.execute("SELECT section, name FROM written").fetchall()
    connection.close()
    assert ("learned_kinds", "Broom") in changes and ("learned_kinds", "Mug") not in changes


def test_nobody_undoes_what_somebody_else_saved(tmp_path):
    path = tmp_path / "learned.db"
    grown("Mug").save(path)
    one, other = (KnowledgeBase.load(path, Library()) for _ in range(2))
    one.kind_or_new("Broom", Item)
    one.save(path)
    one.save(path)  # the same one may go on
    with pytest.raises(FileError, match="somebody else"):
        other.save(path)
    assert "Broom" in KnowledgeBase.load(path, Library()).learned_kinds


def test_a_new_knowledge_base_does_not_replace_an_old_one(tmp_path):
    grown("Mug").save(tmp_path / "learned.db")
    with pytest.raises(FileError, match="somebody else"):
        grown("Broom").save(tmp_path / "learned.db")


def test_if_saving_fails_the_file_is_as_before(tmp_path, monkeypatch):
    path = tmp_path / "learned.db"
    knowledge = grown("Mug")
    knowledge.save(path)
    before = read_database(path)
    knowledge.kind_or_new("Broom", Item)
    monkeypatch.setattr("kr_systems.knowledge_systems.frames.boundary.database._rows", lambda data: {("x", "y"): (0, object())})
    with pytest.raises(FileError):
        knowledge.save(path)
    assert read_database(path) == before


@pytest.mark.parametrize("content", [b"", b"nonsense", b"SQLite format 3\x00" + b"x" * 500])
def test_a_damaged_database_is_said_to_be_one(tmp_path, content):
    path = tmp_path / "learned.db"
    path.write_bytes(content)
    with pytest.raises(FileError):
        KnowledgeBase.load(path, Library())


def test_a_missing_one_is_not_made_by_reading_it(tmp_path):
    with pytest.raises(FileError):
        KnowledgeBase.load(tmp_path / "learned.db", Library())
    assert not (tmp_path / "learned.db").exists()
