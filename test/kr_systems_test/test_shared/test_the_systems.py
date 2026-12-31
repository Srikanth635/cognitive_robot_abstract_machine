"""
What every system that builds on the core has in common, checked for each that can be found.  Each has to do the same in the same way, and none
needs another.
"""

import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest

import kr_systems
from kr_systems import Contract, KnowledgeError, KnowledgeSystem, Model, NobodyThere, Statement, ValueOf, YesOrNo

SYSTEMS = {
    "properties": "Properties",
    "frames": "Frames",
    "sensorimotor": "SensorimotorSystem",
}
"""The class by the package that has it.  Those that are not installed are skipped."""


def below(kind):
    for each in kind.__subclasses__():
        yield each
        yield from below(each)


@pytest.fixture(scope="module", params=SYSTEMS)
def system(request):
    name = SYSTEMS[request.param]
    made = getattr(pytest.importorskip(f"kr_systems.knowledge_systems.{request.param}"), name)()
    if not isinstance(made, KnowledgeSystem):
        pytest.skip(f"{request.param} does not build on the core yet")
    return made


def package(system):
    return next(name for each in type(system).__mro__ for name in SYSTEMS if f"{each.__module__}.".startswith(f"kr_systems.knowledge_systems.{name}."))


def test_everything_stored_can_be_the_domain_of_a_variable(system):
    from krrood.entity_query_language.factories import entity, variable

    kind = type(system.stored[0])
    assert entity(variable(kind, system.stored)).tolist()


def test_what_a_model_said_is_a_hypothesis_and_says_who_said_it(system):
    assert all(isinstance(each, Statement) for each in system.statements)
    assert all(each.is_hypothesis for each in system.statements if each.said_by is not None)
    assert all(each.said_by is None or isinstance(each.said_by, str) for each in system.statements)


def test_nobody_is_asked_outside_of_asking(system):
    class Nobody(Model):
        def answer(self, question):
            raise NobodyThere("nobody")

    with system.asking(Nobody(), most=1) as asked:
        if system.in_use:
            assert type(system).in_use() is system
    assert "nobody" not in str(asked) and not system._asking


def test_questions_predicates_and_errors_build_on_those_of_the_core(system):
    mine = f"kr_systems.knowledge_systems.{package(system)}"
    module = sys.modules[mine]
    contracts = [each for each in below(Contract) if each.__module__.startswith(mine) and not inspect.isabstract(each)]
    assert contracts
    errors = [each for each in vars(module).values() if isinstance(each, type) and issubclass(each, Exception)]
    assert all(issubclass(each, KnowledgeError) for each in errors)
    asked = [each for each in (*below(YesOrNo), *below(ValueOf)) if each.__module__.startswith(mine) and "__dataclass_fields__" in vars(each)]
    assert asked and all(each.about in each.__dataclass_fields__ and each.__doc__ for each in asked)


@pytest.mark.parametrize("name", SYSTEMS)
def test_a_system_needs_no_other(name):
    """It is loaded by itself, as it is installed."""
    pytest.importorskip(f"kr_systems.knowledge_systems.{name}")
    code = f"import sys; from kr_systems.knowledge_systems import {name}; print(*sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert loaded.returncode == 0, loaded.stderr
    loaded_systems = {each.split(".")[2] for each in loaded.stdout.split() if each.startswith("kr_systems.knowledge_systems.")}
    assert loaded_systems == {name}


def test_the_core_knows_none_of_them():
    source = "".join(each.read_text() for each in Path(kr_systems.__file__).parent.glob("*.py"))
    assert not re.search(r"kr_systems\.(knowledge_systems|world\b|coordinator|planner|language_model_backend|careful_execution)", source)
