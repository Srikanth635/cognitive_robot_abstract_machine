"""
The docstrings of the fields of a class: the string written below each field, whole, as
PEP 257 attribute docstrings document a field.
"""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


# %% module attributes
class ModuleAttribute(StrEnum):
    """
    The attributes of a module this package reads by name.
    """

    FILE = "__file__"
    """
    The file a module was read from, which a module built in memory lacks.
    """


# %% field docstrings
@dataclass(frozen=True, kw_only=True)
class AttributeDocstrings:
    """
    The docstrings written below the fields a class declares in its own body.
    """

    described_class: type
    """
    The class whose fields are documented.
    """

    def by_attribute_name(self) -> dict[str, str]:
        """
        :return: The whole docstring of each field, by field name; nothing for a class
            whose module was read from no file.
        """
        return {
            declaration.target.id: docstring
            for declaration, docstring in self._documented_declarations()
            if isinstance(declaration, ast.AnnAssign)
            and isinstance(declaration.target, ast.Name)
        }

    def by_member_name(self) -> dict[str, str]:
        """
        :return: The whole docstring of each member an enumeration declares, by member
            name; nothing for a class whose module was read from no file.
        """
        return {
            declaration.targets[0].id: docstring
            for declaration, docstring in self._documented_declarations()
            if isinstance(declaration, ast.Assign)
            and len(declaration.targets) == 1
            and isinstance(declaration.targets[0], ast.Name)
        }

    def _documented_declarations(self) -> list[tuple[ast.stmt, str]]:
        """
        :return: Each statement of the class's body that a string follows, with that
            string as its docstring; nothing for a class whose module was read from no
            file.
        """
        module = sys.modules.get(self.described_class.__module__)
        if module is None:
            return []
        module_file = vars(module).get(ModuleAttribute.FILE)
        if module_file is None or not Path(module_file).is_file():
            return []
        source = textwrap.dedent(inspect.getsource(self.described_class))
        body = ast.parse(source).body[0].body
        return [
            (declaration, inspect.cleandoc(following.value.value))
            for declaration, following in zip(body, body[1:])
            if isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ]
