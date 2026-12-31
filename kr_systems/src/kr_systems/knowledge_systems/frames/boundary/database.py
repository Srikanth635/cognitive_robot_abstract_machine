"""
The same records as in a JSON file, in an SQLite database.  Each frame and each observation is a row of its own, so
that saving writes only what is new, however much was learned before.  It happens in one transaction: all of it or nothing.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import typing
from collections.abc import Iterator
from pathlib import Path

from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FileError

SUFFIXES = (".db", ".sqlite", ".sqlite3")
PATIENCE = 10.0
"""For how many seconds to wait for another program that is saving."""
TABLES = """
CREATE TABLE IF NOT EXISTS sections (name TEXT PRIMARY KEY, shape TEXT NOT NULL, value TEXT);
CREATE TABLE IF NOT EXISTS records (
    section TEXT NOT NULL, name TEXT NOT NULL, position INTEGER NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY (section, name)
);
"""

Rows = dict[tuple[str, str], tuple[int, str]]


def is_database(path: Path) -> bool:
    return path.suffix in SUFFIXES


def read_database(path: Path) -> tuple[dict[str, typing.Any], int]:
    """
    What was written, and how often something was written so far.

    :raises FileError: if it is not a file that :func:`write_database` could have written.
    """
    if not path.exists():
        raise FileError(f"{path} cannot be read: there is no such file.")
    with _connected(path, "read") as connection:
        if (state := connection.execute("PRAGMA quick_check").fetchone()[0]) != "ok":
            raise FileError(f"{path} cannot be read: it is damaged ({state}).")
        data: dict[str, typing.Any] = {}
        for name, shape, value in connection.execute("SELECT name, shape, value FROM sections ORDER BY rowid"):
            data[name] = {"dict": {}, "list": []}[shape] if shape != "value" else json.loads(value)
        for section, name, value in connection.execute("SELECT section, name, value FROM records ORDER BY position"):
            if isinstance(data[section], dict):
                data[section][name] = json.loads(value)
            else:
                data[section].append(json.loads(value))
        return data, _revision(connection)


def write_database(path: Path, data: dict[str, typing.Any], revision: int | None) -> int:
    """
    Add what is new, replace what has changed and remove what is gone.

    :param revision: how often something had been written when the data was read, or None if it was not read from here.
    :return: how often something was written now.
    :raises FileError: if somebody else has written since, whose work this would undo, or if there can be no such file.
    """
    with contextlib.suppress(OSError):
        path.parent.mkdir(parents=True, exist_ok=True)
    with _connected(path, "written") as connection:
        connection.executescript(TABLES)
        connection.execute("BEGIN IMMEDIATE")
        found = _revision(connection)
        if found != (revision or 0):
            raise FileError(
                f"{path} was changed by somebody else in the meantime. Load it again, or save under another name."
            )
        sections = {name: _shaped(value) for name, value in data.items()}
        connection.execute("DELETE FROM sections")
        connection.executemany("INSERT INTO sections VALUES (?, ?, ?)", [(n, *s) for n, s in sections.items()])
        new = _rows(data)
        old: Rows = {
            (section, name): (position, value)
            for section, name, position, value in connection.execute("SELECT * FROM records")
        }
        connection.executemany(
            "DELETE FROM records WHERE section = ? AND name = ?", [key for key in old if key not in new]
        )
        connection.executemany(
            "INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?)",
            [(*key, *row) for key, row in new.items() if old.get(key) != row],
        )
        connection.execute(f"PRAGMA user_version = {found + 1}")
        connection.execute("COMMIT")
        return found + 1


@contextlib.contextmanager
def _connected(path: Path, wanted: str) -> Iterator[sqlite3.Connection]:
    """Whatever is not committed when it ends, for whatever reason, is as if it had not been."""
    try:
        connection = sqlite3.connect(path, timeout=PATIENCE, isolation_level=None)
        try:
            yield connection
        finally:
            connection.close()
    except (sqlite3.Error, ValueError, KeyError, AttributeError) as error:
        raise FileError(f"{path} cannot be {wanted}: {error}.") from error


def _revision(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA user_version").fetchone()[0]


def _shaped(value: typing.Any) -> tuple[str, str | None]:
    match value:
        case dict():
            return "dict", None
        case list():
            return "list", None
    return "value", json.dumps(value)


def _rows(data: dict[str, typing.Any]) -> Rows:
    rows: Rows = {}
    for section, value in data.items():
        if isinstance(value, dict | list):
            entries = value.items() if isinstance(value, dict) else ((str(i), v) for i, v in enumerate(value))
            rows |= {(section, name): (i, json.dumps(entry)) for i, (name, entry) in enumerate(entries)}
    return rows
