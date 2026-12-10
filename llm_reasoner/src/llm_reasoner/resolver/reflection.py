"""
The slots of a query, read from the query and the classes it describes: what each slot
asks for, its type, docstring and default, and the candidates it ranges over.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import re
import sys
import types
from dataclasses import dataclass, field

from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.variable import Literal
from krrood.entity_query_language.factories import the
from krrood.entity_query_language.operators.causal import Cause
from krrood.entity_query_language.query.match import AttributeMatch, Match
from krrood.patterns.classproperty import classproperty
from krrood.patterns.mixin import ParameterMixin
from krrood.utils import recursive_subclasses
from typing_extensions import Any, Union, get_args, get_origin

from llm_reasoner.attribute_docstrings import AttributeDocstrings


# %% slot kinds
class SlotKind(enum.Enum):
    """
    The kind of knowledge a slot is missing.
    """

    VALUE = enum.auto()
    """
    A value that does not exist yet and may be generated.
    """

    REFERENT = enum.auto()
    """
    An individual that is selected from candidates, never invented.
    """

    SORTAL = enum.auto()
    """
    A kind rather than an individual, declared as ``type[T]`` and selected from ``T`` and
    its subclasses.
    """

    STATED = enum.auto()
    """
    A value that is neither plain nor an individual, such as a pose, which a sub-agent
    states in a form of its own and reads back.
    """

    BOUND = enum.auto()
    """
    Already given by the caller, and so context rather than a question.
    """

    DEFAULTED = enum.auto()
    """
    Not named by the caller and declared by the queried class itself or by a parameter
    mixin it inherits, so it keeps its default unless given a value a model may state
    outright.
    """

    UNSTATABLE = enum.auto()
    """
    Not named by the caller and declared by the queried class itself or by a parameter
    mixin it inherits, but of a type no model states, so it always keeps its default;
    shown for information only.
    """

    INHERITED = enum.auto()
    """
    Not named by the caller and declared by a class the queried class specialises other
    than a parameter mixin, so it always keeps its default; shown for information only.
    """


# %% slots
@dataclass(frozen=True, kw_only=True)
class DeclaredDefault:
    """
    The default a class declares for one of its fields.
    """

    value: Any
    """
    The value the class uses when none is given.
    """


@dataclass(frozen=True, kw_only=True)
class SlotGroup:
    """
    The nested description a slot is filled through.
    """

    path: str
    """
    The access path of the attribute holding the nested description.
    """

    described_type: type
    """
    The type of the nested description.
    """

    docstring: str | None
    """
    The docstring of the attribute holding the nested description, which says what the
    nested description is for.
    """


@dataclass(kw_only=True)
class Slot:
    """
    One leaf of a match, described by reflection over the query.
    """

    path: str
    """
    The dotted access path, which names the slot in the query, the prompt and the answer.
    """

    declared_type: Any
    """
    The annotated type of the attribute, which may be a union.
    """

    kind: SlotKind
    """
    What kind of knowledge is missing.
    """

    owner: type
    """
    The class the attribute is matched on.
    """

    attribute_name: str
    """
    The bare field name on the owner.
    """

    docstring: str | None = None
    """
    The attribute's own docstring, when it has one.
    """

    declared_default: DeclaredDefault | None = None
    """
    The default the owner declares for the attribute, when it declares one.
    """

    alternatives: list[type] | None = None
    """
    The union branches, when the declared type is a union.
    """

    sortal_base: type | None = None
    """
    The class a sortal slot ranges over, when the slot asks for a kind.
    """

    candidates: list[Any] | None = None
    """
    The individuals or kinds the slot chooses from, when it selects one.
    """

    bound_value: Any = None
    """
    The value the caller gave, when the slot is bound.
    """

    group: SlotGroup | None = None
    """
    The nested description the slot belongs to, or ``None`` when the slot sits directly
    on the constructed type.
    """

    @property
    def type_name(self) -> str:
        """
        The declared type as a prompt names it, the branches of a union joined by "or".
        """
        if self.sortal_base is not None:
            return f"a kind of {self.sortal_base.__name__}"
        if self.alternatives is not None:
            return " or ".join(
                alternative.__name__ for alternative in self.alternatives
            )
        return self.declared_type.__name__

    @property
    def is_open(self) -> bool:
        """
        Whether a model has to answer for the slot.
        """
        return self.kind not in (
            SlotKind.BOUND,
            SlotKind.DEFAULTED,
            SlotKind.UNSTATABLE,
            SlotKind.INHERITED,
        )

    @property
    def is_given(self) -> bool:
        """
        Whether the caller gave the slot's value.
        """
        return self.kind is SlotKind.BOUND

    @property
    def may_be_empty(self) -> bool:
        """
        Whether the slot may be answered with nothing, which its class allows by
        defaulting the field to ``None``.
        """
        return self.declared_default is not None and self.declared_default.value is None

    @property
    def selects_a_candidate(self) -> bool:
        """
        Whether the slot is answered by choosing one of its candidates.
        """
        return self.kind in (SlotKind.REFERENT, SlotKind.SORTAL)

    @property
    def decodable_types(self) -> list[type]:
        """
        The types a value for the slot may take, in declaration order: the branches of a
        union, or the one declared type.
        """
        if self.alternatives is not None:
            return self.alternatives
        return [self.declared_type]


# %% reflection
@dataclass(kw_only=True)
class SlotReflector:
    """
    Flattens a match into the slots a model has to answer for.
    """

    stated_types: tuple[type, ...] = ()
    """
    The types whose values a sub-agent states in a form of its own.
    """

    docstrings_by_class: dict[type, dict[str, str]] = field(
        default_factory=dict, init=False
    )
    """
    The attribute docstrings read so far, by declaring class.
    """

    @classproperty
    def generatable_types(cls) -> tuple[type, ...]:
        """
        The types whose values a model may invent outright, besides enumerations.
        """
        return (bool, int, float, str)

    @classproperty
    def union_origins(cls) -> tuple[Any, ...]:
        """
        The origins identifying a union annotation, in both spellings of one.
        """
        return (Union, types.UnionType)

    @classproperty
    def sortal_annotation(cls) -> re.Pattern[str]:
        """
        Matches a string annotation of the form ``type[X]``, capturing ``X``.
        """
        return re.compile(r"^(?:typing\.)?[Tt]ype\[\s*([\w.]+)\s*]$")

    def reflect(self, *, expression: Match) -> list[Slot]:
        """
        :param expression: The match to reflect over.
        :return: One slot per leaf, in breadth-first order. A nested match contributes
            its own leaves and no slot of its own.
        """
        return [
            self._slot(attribute_match=attribute_match)
            for attribute_match in expression._matches_with_variables_
        ]

    @staticmethod
    def individuals_named_in_conditions(*, expression: Match) -> list[Any]:
        """
        :param expression: The match to reflect over.
        :return: The values the conditions put on the match compare with, each once,
            in the order the conditions name them.
        """
        named: list[Any] = []
        for condition in expression._where_conditions_:
            for part in condition._all_expressions_:
                if isinstance(part, Literal) and not any(
                    part._value_ is known for known in named
                ):
                    named.append(part._value_)
        return named

    def defaulted_slots(self, *, expression: Match) -> list[Slot]:
        """
        :param expression: The match to reflect over.
        :return: One slot per field of the matched class that the match does not name
            and that declares a default, in the order the class declares them, of the
            kind :meth:`_default_kind` gives.
        """
        owner = expression._type_
        if not dataclasses.is_dataclass(owner):
            return []
        left_out = [
            declared.name
            for declared in dataclasses.fields(owner)
            if declared.init
            and not declared.name.startswith("_")
            and declared.name not in expression._kwargs_
        ]
        if not left_out:
            return []
        parameter_names = {
            name
            for ancestor in owner.__mro__
            if ancestor is owner or issubclass(ancestor, ParameterMixin)
            for name in inspect.get_annotations(ancestor)
        }
        return [
            dataclasses.replace(
                slot,
                kind=self._default_kind(
                    slot=slot,
                    declared_as_parameter=slot.attribute_name in parameter_names,
                ),
            )
            for slot in self.reflect(
                expression=the(owner)(**{name: ... for name in left_out})
            )
            if slot.declared_default is not None
        ]

    @staticmethod
    def _default_kind(*, slot: Slot, declared_as_parameter: bool) -> SlotKind:
        """
        :param slot: The slot of a field left to its default, reflected as left open.
        :param declared_as_parameter: Whether the queried class or a
            :class:`ParameterMixin` it inherits declares the field.
        :return: Defaulted for a parameter a model may state, unstatable for any other
            parameter, inherited for a field of a class the queried class specialises.
        """
        if not declared_as_parameter:
            return SlotKind.INHERITED
        if slot.kind in (SlotKind.VALUE, SlotKind.STATED):
            return SlotKind.DEFAULTED
        return SlotKind.UNSTATABLE

    def _slot(self, *, attribute_match: AttributeMatch) -> Slot:
        """
        :param attribute_match: One leaf of a match.
        :return: The slot describing it.
        """
        declared_type = attribute_match.assigned_variable._type_
        assigned_value = attribute_match.assigned_value
        owner = attribute_match._parent_._type_
        attribute_name = attribute_match.attribute_name
        alternatives = self.union_alternatives(declared_type=declared_type)
        sortal_base = self._sortal_base(
            owner=owner, attribute_name=attribute_name, assigned_value=assigned_value
        )
        kind = self._kind(
            declared_type=declared_type,
            alternatives=alternatives,
            assigned_value=assigned_value,
            sortal_base=sortal_base,
        )
        return Slot(
            path=attribute_match.name_from_variable_access_path,
            declared_type=declared_type,
            kind=kind,
            owner=owner,
            attribute_name=attribute_name,
            docstring=self._docstring(owner=owner, attribute_name=attribute_name),
            declared_default=self._declared_default(
                owner=owner, attribute_name=attribute_name
            ),
            alternatives=alternatives,
            sortal_base=sortal_base,
            candidates=self._candidates(
                sortal_base=sortal_base, assigned_value=assigned_value
            ),
            bound_value=assigned_value if kind is SlotKind.BOUND else None,
            group=self._group(attribute_match=attribute_match),
        )

    # %% classification
    @classmethod
    def union_alternatives(cls, *, declared_type: Any) -> list[type] | None:
        """
        :param declared_type: An annotated type.
        :return: The branches of a union other than ``None``, or ``None`` when the
            annotation is not a union.
        """
        if get_origin(declared_type) not in cls.union_origins:
            return None
        return [
            argument
            for argument in get_args(declared_type)
            if argument is not type(None)
        ]

    @classmethod
    def is_generatable(cls, *, declared_type: Any) -> bool:
        """
        :param declared_type: An annotated type.
        :return: Whether a model may invent a value of this type outright.
        """
        if not isinstance(declared_type, type):
            return False
        return issubclass(declared_type, (enum.Enum, *cls.generatable_types))

    @staticmethod
    def _is_left_open(*, assigned_value: Any) -> bool:
        """
        :param assigned_value: What the caller wrote in the slot.
        :return: Whether the caller left the slot's value unspecified: as ``...``, or as
            a cause, which this package has no causal graph to resolve.
        """
        return assigned_value is Ellipsis or isinstance(assigned_value, Cause)

    def _kind(
        self,
        *,
        declared_type: Any,
        alternatives: list[type] | None,
        assigned_value: Any,
        sortal_base: type | None,
    ) -> SlotKind:
        """
        :param declared_type: The annotated type of the attribute.
        :param alternatives: The union branches, when the annotation is a union.
        :param assigned_value: What the caller wrote in the slot.
        :param sortal_base: The class a sortal slot ranges over, when it is one.
        :return: What kind of knowledge the slot is missing. A union of generatable
            branches is a value, since a model can choose the branch from context; a
            slot with a branch of a stated type is stated.
        """
        if isinstance(assigned_value, SymbolicExpression):
            return SlotKind.REFERENT
        if not self._is_left_open(assigned_value=assigned_value):
            return SlotKind.BOUND
        if sortal_base is not None:
            return SlotKind.SORTAL
        generated_types = [declared_type] if alternatives is None else alternatives
        if any(
            isinstance(generated, type) and issubclass(generated, self.stated_types)
            for generated in generated_types
        ):
            return SlotKind.STATED
        if all(
            self.is_generatable(declared_type=generated)
            for generated in generated_types
        ):
            return SlotKind.VALUE
        return SlotKind.REFERENT

    def _sortal_base(
        self, *, owner: type, attribute_name: str, assigned_value: Any
    ) -> type | None:
        """
        :param owner: The class the attribute is matched on.
        :param attribute_name: The field name on the owner.
        :param assigned_value: What the caller wrote in the slot.
        :return: The class an open slot ranges over when its annotation, as written,
            asks for a kind; ``None`` otherwise.

        .. note:: krrood unwraps ``type[T]`` to ``T``, so only the annotation as written
            tells a kind from an individual of the same type.
        """
        if not self._is_left_open(assigned_value=assigned_value):
            return None
        annotation = self._written_annotation(
            owner=owner, attribute_name=attribute_name
        )
        if isinstance(annotation, str):
            return self._sortal_base_named(annotation=annotation, owner=owner)
        if get_origin(annotation) is not type:
            return None
        arguments = get_args(annotation)
        if not arguments or not isinstance(arguments[0], type):
            return None
        return arguments[0]

    @staticmethod
    def _written_annotation(*, owner: type, attribute_name: str) -> Any:
        """
        :param owner: The class the attribute is matched on.
        :param attribute_name: The field name on the owner.
        :return: The annotation as it was written, a string when its module defers
            evaluation, or ``None`` when the attribute is not annotated. No other
            annotation of the class is evaluated.
        """
        for ancestor in owner.__mro__:
            annotations = inspect.get_annotations(ancestor)
            if attribute_name in annotations:
                return annotations[attribute_name]
        return None

    def _sortal_base_named(self, *, annotation: str, owner: type) -> type | None:
        """
        :param annotation: An annotation whose evaluation is deferred.
        :param owner: The class declaring it, whose module resolves the name.
        :return: The class the annotation ranges over when it reads ``type[X]`` and
            ``X`` names a class of that module; ``None`` otherwise.
        """
        matched = self.sortal_annotation.match(annotation.strip())
        module = sys.modules.get(owner.__module__)
        if matched is None or module is None:
            return None
        resolved = vars(module).get(matched.group(1).split(".")[-1])
        return resolved if isinstance(resolved, type) else None

    # %% candidates, defaults and documentation
    @staticmethod
    def _candidates(
        *, sortal_base: type | None, assigned_value: Any
    ) -> list[Any] | None:
        """
        :param sortal_base: The class a sortal slot ranges over, when it is one.
        :param assigned_value: What the caller wrote in the slot.
        :return: The kinds a sortal slot chooses from, the individuals the variable in
            the slot ranges over, or ``None`` when the slot holds neither.
        """
        if sortal_base is not None:
            return [sortal_base, *recursive_subclasses(sortal_base)]
        if isinstance(assigned_value, SymbolicExpression):
            return list(assigned_value.tolist())
        return None

    def _group(self, *, attribute_match: AttributeMatch) -> SlotGroup | None:
        """
        :param attribute_match: One leaf of a match.
        :return: The nested description the leaf belongs to, or ``None`` when it sits
            directly on the constructed type.
        """
        nesting_node = attribute_match._parent_
        if not isinstance(nesting_node, AttributeMatch):
            return None
        return SlotGroup(
            path=nesting_node.name_from_variable_access_path,
            described_type=nesting_node._type_,
            docstring=self._docstring(
                owner=nesting_node._parent_._type_,
                attribute_name=nesting_node.attribute_name,
            ),
        )

    @staticmethod
    def _declared_default(
        *, owner: type, attribute_name: str
    ) -> DeclaredDefault | None:
        """
        :param owner: The class the attribute is matched on.
        :param attribute_name: The field name on the owner.
        :return: The default the owner declares for the field, or ``None`` when it
            declares none or is no dataclass.
        """
        if not dataclasses.is_dataclass(owner):
            return None
        declared_fields = {
            declared.name: declared for declared in dataclasses.fields(owner)
        }
        if attribute_name not in declared_fields:
            return None
        declared = declared_fields[attribute_name]
        if declared.default is not dataclasses.MISSING:
            return DeclaredDefault(value=declared.default)
        if declared.default_factory is not dataclasses.MISSING:
            return DeclaredDefault(value=declared.default_factory())
        return None

    def _docstring(self, *, owner: type, attribute_name: str) -> str | None:
        """
        :param owner: The class the attribute is matched on.
        :param attribute_name: The field name on the owner.
        :return: The attribute's whole docstring, written in the owner or in the class
            it specialises that declares the field; ``None`` when it has none.
        """
        for ancestor in owner.__mro__:
            if ancestor not in self.docstrings_by_class:
                self.docstrings_by_class[ancestor] = AttributeDocstrings(
                    described_class=ancestor
                ).by_attribute_name()
            if attribute_name in self.docstrings_by_class[ancestor]:
                return self.docstrings_by_class[ancestor][attribute_name]
        return None
