"""
Only one folder knows the classes of the digital twin, Coraplex, Giskard and the others.

So a class that CRAM moves or renames is corrected in one place.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import kr_systems
from kr_systems import cram_interface

ROOT = Path(kr_systems.__file__).parent

INTERFACE = Path(cram_interface.__file__).parent

KEPT_IN_THE_INTERFACE = {
    "coraplex",
    "cramph",
    "giskardpy",
    "physics_simulators",
    "segmind",
    "semantic_digital_twin",
}
"""
The packages of CRAM above KRROOD.
"""

KNOWS_ONLY_KRROOD = [
    "kr_systems",
    "kr_systems.coordinator",
    "kr_systems.knowledge_systems.causal",
    "kr_systems.knowledge_systems.frames",
    "kr_systems.knowledge_systems.image_schemas",
    "kr_systems.knowledge_systems.physics",
    "kr_systems.knowledge_systems.properties",
    "kr_systems.knowledge_systems.sensorimotor",
]
"""
What has to be usable without the rest of CRAM.
"""


def imported_packages(*, path: Path) -> set[str]:
    """
    :return: The packages that a module imports, wherever in it that is.
    """
    found = set()
    for each in ast.walk(ast.parse(path.read_text())):
        if isinstance(each, ast.Import):
            found |= {name.name.partition(".")[0] for name in each.names}
        elif isinstance(each, ast.ImportFrom) and not each.level:
            found.add(each.module.partition(".")[0])
    return found


def test_nothing_else_imports_cram():
    importing = {
        path.relative_to(ROOT).as_posix(): names
        for path in ROOT.rglob("*.py")
        if INTERFACE not in path.parents and path.name != "ormatic_interface.py"
        if (names := imported_packages(path=path) & KEPT_IN_THE_INTERFACE)
    }
    assert importing == {}


@pytest.mark.parametrize("name", KNOWS_ONLY_KRROOD)
def test_it_loads_nothing_of_cram_but_krrood(name):
    code = f"import sys; import {name}; print(*sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    packages = {each.partition(".")[0] for each in loaded.stdout.split()}
    assert "krrood" in packages
    assert not packages & KEPT_IN_THE_INTERFACE


@pytest.mark.parametrize(
    "path", sorted(INTERFACE.glob("[!_]*.py")), ids=lambda path: path.stem
)
def test_nothing_in_the_interface_is_left_over(path):
    offered = {
        each.asname or each.name
        for statement in ast.parse(path.read_text()).body
        if isinstance(statement, ast.ImportFrom)
        and statement.module.partition(".")[0] in KEPT_IN_THE_INTERFACE
        for each in statement.names
    }
    used = {
        each.name
        for other in ROOT.rglob("*.py")
        for statement in ast.walk(ast.parse(other.read_text()))
        if isinstance(statement, ast.ImportFrom)
        and statement.module == f"{cram_interface.__name__}.{path.stem}"
        for each in statement.names
    }
    assert offered <= used
