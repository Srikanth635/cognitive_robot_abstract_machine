"""
What CRAM's own documentation says of a class and of its fields, as plain text.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap

def summary(described_class: type) -> str:
    """
    :param described_class: An action or a kind of thing.
    :return: The first paragraph of its documentation in CRAM, as plain text.
    """
    documentation = inspect.getdoc(described_class) or described_class.__name__
    return _plain(documentation.split("\n\n")[0])


def described(action: type[Action], name: str) -> str:
    """
    :return: What stands under a field in CRAM, up to where it says what happens without
        it.
    """
    for each in action.__mro__:
        if name not in vars(each).get("__annotations__", {}):
            continue
        documentation = _field_documentation(each, name)
        if documentation is not None:
            return _plain(documentation.partition("``None``")[0])
    return name.replace("_", " ")


def _field_documentation(owner: type, name: str) -> str | None:
    """
    :param owner: The class that the field is written in.
    :return: The text below the field, if there is one.
    """
    source = textwrap.dedent(inspect.getsource(owner))
    body = ast.parse(source).body[0].body
    for statement, following in zip(body, body[1:], strict=False):
        match statement, following:
            case (
                ast.AnnAssign(target=ast.Name(id=found)),
                ast.Expr(value=ast.Constant(value=str(text))),
            ) if (
                found == name
            ):
                return inspect.cleandoc(text)
    return None


def _plain(text: str) -> str:
    """
    :return: A text without the markup of references and code.
    """
    text = re.sub(r":\w+:`~?(?:[\w.]*\.)?([\w ]+)`", r"\1", text)
    return re.sub(r"\s+", " ", text.replace("``", "")).strip()
