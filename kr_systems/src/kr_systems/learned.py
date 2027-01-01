"""What models have said so far, kept in a file so that nobody is asked twice."""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import json
import os
import tempfile
import typing
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

from kr_systems.errors import DamagedFile, KnowledgeError

Entry = dict[str, typing.Any]
"""``model``, ``when`` and ``answer``."""


class Learned:
    """
    Answers by their sort and by what they are about.  They are kept as they were given, and whoever uses them reads and checks them again
    each time, so a check that was added later holds for them too.  An entry can be corrected or deleted in the file by hand.
    """

    def __init__(
        self,
        path: Path | str | None,
        sorts: Sequence[str],
        needs: Sequence[str] = (),
        error: type[KnowledgeError] = DamagedFile,
        added_later: Sequence[str] = (),
        sets_damaged_aside: bool = False,
    ):
        """
        :param path: the file, or None to forget everything with this object.
        :param sorts: such as ``("things", "materials")``.
        :param needs: the fields that every answer has.
        :param error: what is raised if the file is damaged.
        :param added_later: those of the sorts that files from before do not have, which is no damage.
        :param sets_damaged_aside: whether an entry that lacks something is only left out, see :attr:`damaged`, and not raised as an error.
        """
        self.path = None if path is None else Path(path)
        self._needs, self._error, self._added_later = needs, error, frozenset(added_later)
        self._sets_damaged_aside = sets_damaged_aside
        self._entries: dict[str, dict[str, Entry]] = {sort: {} for sort in sorts}
        self.damaged: dict[str, dict[str, typing.Any]] = {sort: {} for sort in sorts}
        """The entries that lack something, by their sort and name.  They stay in the file, so that somebody can put them right."""
        self._read()

    def __getitem__(self, sort: str) -> Mapping[str, Entry]:
        return self._entries[sort]

    def note(self, sort: str, name: str, answer: typing.Any, model: str) -> Entry:
        return self.change(sort=sort, name=name, answer=lambda _: answer, model=model)

    def change(self, *, sort: str, name: str, answer: Callable[[Entry | None], typing.Any], model: str) -> Entry:
        """
        Notes an answer that builds on the one from before, such as one more in a list.

        :param answer: what to note, given the entry that is in the file now, or None.
        """
        with nobody_else_changes(self.path):
            self._read()  # somebody else may have learned something meanwhile
            when = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
            entry = {"model": model, "when": when, "answer": answer(self._entries[sort].get(name))}
            self._entries[sort][name] = entry
            self.damaged[sort].pop(name, None)
            self._write()
        return entry

    def forget(self, sort: str, name: str) -> bool:
        """Whether there was anything to forget."""
        with nobody_else_changes(self.path):
            self._read()
            was_there = any(each[sort].pop(name, None) is not None for each in (self._entries, self.damaged))
            self._write()
        return was_there

    def _read(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            data = {sort: {} for sort in self._added_later} | data
            found = {sort: dict(data[sort]) for sort in self._entries}
            damaged = {sort: {name: each for name, each in entries.items() if not self._is_whole(entry=each)} for sort, entries in found.items()}
            if any(damaged.values()) and not self._sets_damaged_aside:
                raise ValueError(f"something is missing in {', '.join(name for entries in damaged.values() for name in entries)}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise self._error(f"{self.path} does not hold what was learned, or is damaged: {error!r}.") from error
        self.damaged = damaged
        # what somebody else forgot is gone here too
        self._entries = {sort: {name: each for name, each in entries.items() if name not in damaged[sort]} for sort, entries in found.items()}

    def _is_whole(self, *, entry: typing.Any) -> bool:
        """
        :return: Whether an entry says who gave the answer, and the answer has every field that it needs.
        """
        if not isinstance(entry, dict) or not {"model", "answer"} <= entry.keys():
            return False
        return not self._needs or (isinstance(entry["answer"], dict) and {*self._needs} <= entry["answer"].keys())

    def _write(self) -> None:
        if self.path is not None:
            write_json(self.path, {sort: self.damaged[sort] | entries for sort, entries in self._entries.items()})


@contextlib.contextmanager
def nobody_else_changes(path: Path | None) -> Iterator[None]:
    """Lets nobody else change a file meanwhile, if there is one.  Its folder is locked, since the file itself is replaced each time."""
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)
        yield
    finally:
        os.close(folder)


def write_json(path: Path, data: typing.Any) -> None:
    """Puts the new file in the place of the old one at once, so that nobody ever reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        file.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.replace(file.name, path)
