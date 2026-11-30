"""
The version of the code a run was made with, as git knows it.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from typing_extensions import Self


# %% asking git
class GitQuestion(tuple, Enum):
    """
    The questions git is asked about the checkout, each as the arguments that ask it.
    """

    COMMIT = ("rev-parse", "HEAD")
    """
    The commit checked out.
    """

    CHANGED_TRACKED_FILES = ("status", "--porcelain", "--untracked-files=no")
    """
    The tracked files changed since that commit, one per line.
    """

    def ask(self, *, directory: Path) -> str | None:
        """
        :param directory: A directory inside the checkout.
        :return: What git answers, ``None`` when git is not installed or the directory
            is in no checkout.
        """
        if shutil.which("git") is None:
            return None
        answered = subprocess.run(
            ["git", "-C", str(directory), *self.value],
            capture_output=True,
            text=True,
            check=False,
        )
        if answered.returncode != 0:
            return None
        return answered.stdout.strip()


# %% the version
@dataclass(frozen=True, kw_only=True)
class CodeVersion:
    """
    The commit the code was checked out at, and whether it was changed since.
    """

    commit: str
    """
    The hash of the commit.
    """

    has_uncommitted_changes: bool
    """
    Whether a tracked file differed from the commit, so that the commit alone does not
    give the code back.
    """

    @classmethod
    def from_checkout(cls) -> Self | None:
        """
        :return: The version of the git checkout this package runs from, ``None`` when
            it runs from none.
        """
        directory = Path(__file__).parent
        commit = GitQuestion.COMMIT.ask(directory=directory)
        if commit is None:
            return None
        return cls(
            commit=commit,
            has_uncommitted_changes=bool(
                GitQuestion.CHANGED_TRACKED_FILES.ask(directory=directory)
            ),
        )
