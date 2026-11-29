"""
Writing the Python vocabulary modules from the ontology declarations: a module is
rendered through a template and formatted as the repository's hook formats Python, so a
regenerated module is what a committed one looks like.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood.code_generation.generator import CodeGenerator
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import Sequence

from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.ontology.vocabulary.modules import OntologyModule, OntologyModules
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
from llm_reasoner.ontology.vocabulary.terms import (
    ClassExpression,
    ComplementOf,
    ConceptReference,
    DescriptionEntity,
    EnumeratedClass,
    ExecutedActionClass,
    ExecutedActionField,
    ExternalIndividual,
    FieldExclusion,
    FieldLink,
    IntersectionOf,
    NamedClass,
    UnionOf,
)
from llm_reasoner.ontology.vocabulary.translation.declarations import (
    ClassDeclaration,
    DescriptorDeclaration,
    FieldDeclaration,
    ModuleDeclaration,
    PythonName,
    ValueKind,
)
from llm_reasoner.ontology.vocabulary.translation.exceptions import (
    GeneratedModuleFormattingFailed,
)
from llm_reasoner.ontology.vocabulary.translation.reading import OntologyReader


# %% names
class TemplateLocation(PathEnumeration):
    """
    Where the writer's templates lie.
    """

    DIRECTORY = Path(__file__).parent / "templates"
    """
    The directory holding the templates.
    """


class TemplateName(StrEnum):
    """
    The templates the writer renders.
    """

    VOCABULARY_MODULE = "vocabulary_module.py.jinja"
    """
    One generated vocabulary module.
    """


class PackageFile(StrEnum):
    """
    The files a generated package holds besides its vocabulary modules.
    """

    INITIALISER = "__init__.py"
    """
    The file that makes a directory a regular Python package.
    """


class TemplateFilter(StrEnum):
    """
    The filters the template writes source text with, by the names it calls them.
    """

    DOCSTRING = "docstring"
    """
    Text made safe to place between triple double quotes.
    """

    PYTHON_STRING = "python_string"
    """
    Text as a Python string literal.
    """

    PYTHON_TUPLE = "python_tuple"
    """
    Strings as a Python tuple literal.
    """

    EXPRESSION_TUPLE = "expression_tuple"
    """
    Class expressions as code constructing a tuple of them.
    """

    OPTIONAL_EXPRESSION = "optional_expression"
    """
    A class expression as code constructing it, or ``None``.
    """

    FIELD_LINK_TUPLE = "field_link_tuple"
    """
    Ties to fields of the executed action as code constructing a tuple of them.
    """

    FIELD_EXCLUSION_TUPLE = "field_exclusion_tuple"
    """
    Fields left aside as code constructing a tuple of them.
    """

    EXECUTED_ACTION_CLASS_TUPLE = "executed_action_class_tuple"
    """
    Classes of executed action as code constructing a tuple of them.
    """


# %% source text
@dataclass(frozen=True, kw_only=True)
class SourceText:
    """
    Writes values as the Python source text constructing them.
    """

    @staticmethod
    @called_positionally
    def docstring(text: str) -> str:
        """
        :return: The text made safe to place between triple double quotes.
        """
        return text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"').strip()

    @staticmethod
    @called_positionally
    def python_string(text: str) -> str:
        """
        :return: The text as a Python string literal.
        """
        return repr(str(text))

    @staticmethod
    @called_positionally
    def python_tuple(items: Sequence[str]) -> str:
        """
        :return: The strings as a Python tuple literal.
        """
        return repr(tuple(items))

    @staticmethod
    @called_positionally
    def expression_tuple(expressions: Sequence[ClassExpression]) -> str:
        """
        :return: Python code constructing a tuple of class expressions.
        """
        written = "".join(
            f"{SourceText.expression(expression=item)}, " for item in expressions
        )
        return f"({written})"

    @staticmethod
    @called_positionally
    def optional_expression(expression: ClassExpression | None) -> str:
        """
        :return: Python code constructing the class expression, or ``None``.
        """
        return (
            "None"
            if expression is None
            else SourceText.expression(expression=expression)
        )

    @staticmethod
    def expression(*, expression: ClassExpression) -> str:
        """
        :return: Python code constructing the class expression.
        """
        if isinstance(expression, NamedClass):
            return f"NamedClass(iri={expression.iri!r})"
        if isinstance(expression, EnumeratedClass):
            members = SourceText.python_tuple(expression.members)
            return f"EnumeratedClass(members={members})"
        if isinstance(expression, ComplementOf):
            operand = SourceText.expression(expression=expression.operand)
            return f"ComplementOf(operand={operand})"
        if isinstance(expression, (IntersectionOf, UnionOf)):
            operands = SourceText.expression_tuple(expression.operands)
            return f"{type(expression).__name__}(operands={operands})"
        arguments = [
            f"property_iri={expression.property_iri!r}",
            f"quantifier=Quantifier.{expression.quantifier.name}",
        ]
        if expression.filler is not None:
            arguments.append(
                f"filler={SourceText.expression(expression=expression.filler)}"
            )
        if expression.value is not None:
            arguments.append(f"value={expression.value!r}")
        if expression.cardinality is not None:
            arguments.append(f"cardinality={expression.cardinality!r}")
        return f"PropertyRestriction({', '.join(arguments)})"

    @staticmethod
    def executed_action_field(*, field: ExecutedActionField) -> str:
        """
        :return: Python code constructing the field of an executed action.
        """
        return f"{ExecutedActionField.__name__}(iri={field.iri!r})"

    @staticmethod
    @called_positionally
    def field_link_tuple(links: Sequence[FieldLink]) -> str:
        """
        :return: Python code constructing a tuple of ties to fields.
        """
        written = "".join(
            f"{FieldLink.__name__}(kind={type(link.kind).__name__}.{link.kind.name}, "
            f"field={SourceText.executed_action_field(field=link.field)}, "
            f"stating_ontology_iri={link.stating_ontology_iri!r}), "
            for link in links
        )
        return f"({written})"

    @staticmethod
    @called_positionally
    def field_exclusion_tuple(exclusions: Sequence[FieldExclusion]) -> str:
        """
        :return: Python code constructing a tuple of fields left aside.
        """
        written = "".join(
            f"{FieldExclusion.__name__}("
            f"field={SourceText.executed_action_field(field=exclusion.field)}, "
            f"stating_ontology_iri={exclusion.stating_ontology_iri!r}), "
            for exclusion in exclusions
        )
        return f"({written})"

    @staticmethod
    @called_positionally
    def executed_action_class_tuple(classes: Sequence[ExecutedActionClass]) -> str:
        """
        :return: Python code constructing a tuple of classes of executed action.
        """
        written = "".join(
            f"{ExecutedActionClass.__name__}(iri={executing.iri!r}, "
            f"stating_ontology_iri={executing.stating_ontology_iri!r}), "
            for executing in classes
        )
        return f"({written})"


# %% the names one module is rendered with
@dataclass(kw_only=True)
class ModuleRendering:
    """
    The names one module's template needs, written as that module refers to them.
    """

    module: ModuleDeclaration
    """
    The module being rendered.
    """

    def reference(self, *, name: PythonName) -> str:
        """
        :return: How the module refers to a class, enumeration or descriptor.
        """
        return name.reference_from(module=self.module.name)

    def bases(self, *, cls: ClassDeclaration) -> str:
        """
        :return: The base classes of a generated class, as written in its definition.
        """
        if not cls.bases:
            return DescriptionEntity.__name__
        return ", ".join(self.reference(name=base) for base in cls.bases)

    def super_descriptors(self, *, descriptor: DescriptorDeclaration) -> str:
        """
        :return: The base classes of a descriptor class, as written in its definition.
        """
        bases = [
            self.reference(name=base) for base in descriptor.super_descriptors
        ] or [ObjectPropertyDescriptor.__name__]
        return ", ".join(bases)

    def names_partition_base(self) -> bool:
        """
        :return: Whether the module refers to the base of the open value partitions,
            by defining one.
        """
        return any(partition.is_open for partition in self.module.value_partitions)

    def names_class_properties(self) -> bool:
        """
        :return: Whether the module writes a property of a class: the term of a class,
            or that a descriptor's property is symmetric.
        """
        return bool(self.module.classes) or any(
            descriptor.symmetric for descriptor in self.module.descriptors
        )

    def value_type(self, *, declared: FieldDeclaration) -> str:
        """
        :return: The type of one value of a field.
        """
        if declared.value_kind == ValueKind.LITERAL:
            return declared.literal_type
        if declared.value_kind == ValueKind.CONCEPT_REFERENCE:
            return ConceptReference.__name__
        if declared.value_kind == ValueKind.ENTITY:
            return (
                f"{DescriptionEntity.__name__} | {ConceptReference.__name__}"
                f" | {ExternalIndividual.__name__}"
            )
        if declared.value_kind == ValueKind.INDIVIDUAL:
            return ExternalIndividual.__name__
        return self.reference(name=declared.value_type)

    def annotation(self, *, declared: FieldDeclaration) -> str:
        """
        :return: The type annotation of a field.
        """
        if declared.functional:
            return f"{self.value_type(declared=declared)} | None"
        return f"list[{self.value_type(declared=declared)}]"

    @staticmethod
    def default(*, declared: FieldDeclaration) -> str:
        """
        :return: The default argument of a field's ``dataclasses.field`` call.
        """
        if declared.functional:
            return "default=None"
        return "default_factory=list"


# %% the writer
@dataclass(kw_only=True)
class VocabularyWriter:
    """
    Generates the Python vocabulary modules from the ontology.
    """

    reader: OntologyReader
    """
    The reader the module declarations come from.
    """

    generator: CodeGenerator = field(
        default_factory=lambda: CodeGenerator(
            template_directory=str(TemplateLocation.DIRECTORY)
        )
    )
    """
    The code generator rendering the template.
    """

    formatting_passes: int = 3
    """
    How often a rendered module is formatted at most before its text stays the same.
    """

    def __post_init__(self) -> None:
        """
        Gives the template its filters.
        """
        self.generator.environment.filters.update(
            {
                TemplateFilter.DOCSTRING: SourceText.docstring,
                TemplateFilter.PYTHON_STRING: SourceText.python_string,
                TemplateFilter.PYTHON_TUPLE: SourceText.python_tuple,
                TemplateFilter.EXPRESSION_TUPLE: SourceText.expression_tuple,
                TemplateFilter.OPTIONAL_EXPRESSION: SourceText.optional_expression,
                TemplateFilter.FIELD_LINK_TUPLE: SourceText.field_link_tuple,
                TemplateFilter.FIELD_EXCLUSION_TUPLE: SourceText.field_exclusion_tuple,
                TemplateFilter.EXECUTED_ACTION_CLASS_TUPLE: (
                    SourceText.executed_action_class_tuple
                ),
            }
        )

    @classmethod
    def from_shipped_ontologies(cls) -> VocabularyWriter:
        """
        :return: A writer over every module of the ontologies the package ships.
        """
        modules = OntologyModules(registry=OntologyRegistry.from_shipped_files())
        return cls(reader=OntologyReader.from_modules(modules=modules))

    def rendered(self, *, module: OntologyModule) -> str:
        """
        :param module: A module the reader has read.
        :return: The module's source as the template renders it, before formatting.
        """
        declaration = self.reader.module_declaration(module_file=module)
        rendering = ModuleRendering(module=declaration)
        return self.generator.render(
            template_name=str(TemplateName.VOCABULARY_MODULE),
            module=declaration,
            generating_package=__package__,
            packages={
                read.vocabulary_module_name: read.vocabulary_package
                for read in self.reader.modules
            },
            reference=rendering.reference,
            names_partition_base=rendering.names_partition_base(),
            names_class_properties=rendering.names_class_properties(),
            bases=rendering.bases,
            super_descriptors=rendering.super_descriptors,
            annotation=rendering.annotation,
            default=rendering.default,
        )

    def source(self, *, module: OntologyModule) -> str:
        """
        :param module: A module the reader has read.
        :return: The module's formatted source.
        :raises GeneratedModuleFormattingFailed: When its text still changes after the
            formatting passes allowed.
        """
        from krrood.development_tools.formatting import DocstringFormatter

        text = self.rendered(module=module)
        with tempfile.TemporaryDirectory() as scratch_directory:
            scratch = Path(scratch_directory) / module.vocabulary_path.name
            for _ in range(self.formatting_passes):
                scratch.write_text(text)
                formatted = DocstringFormatter().format_file(path=scratch).final_content
                if formatted == text:
                    return text
                text = formatted
        raise GeneratedModuleFormattingFailed(
            output=f"{module.vocabulary_path.name} still changes after "
            f"{self.formatting_passes} passes"
        )

    def write_all(self) -> None:
        """
        Writes every vocabulary module into the generated package of its family,
        creating that package when it does not exist yet.
        """
        for module in self.reader.modules:
            package = module.vocabulary_path.parent
            package.mkdir(parents=True, exist_ok=True)
            for directory in (package.parent, package):
                initialiser = directory / PackageFile.INITIALISER
                if not initialiser.exists():
                    initialiser.write_text(
                        '"""\nThe vocabulary generated from the ontology modules '
                        f'in ``{directory.name}``.\n"""\n\n'
                        "from __future__ import annotations\n"
                    )
            module.vocabulary_path.write_text(self.source(module=module))
