"""
The physics an action relies on: the physical properties of its things, each giving one of the action's quantities its value, and models of what happens, each with variables standing for quantities and equations saying which variable follows from which. A model states what it assumes and where it applies; it is a description to be tested, not a result.

Generated from ``physical-models.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.causality import causal_mechanisms
from llm_reasoner.ontology.vocabulary.generated.structure import conditions_outcomes
from llm_reasoner.ontology.vocabulary.properties import ObjectPropertyDescriptor
from llm_reasoner.ontology.vocabulary.terms import (
    ClassTerm,
    ComplementOf,
    ConceptReference,
    DescriptionEntity,
    EnumeratedClass,
    ExecutedActionClass,
    ExecutedActionField,
    ExternalIndividual,
    FieldExclusion,
    FieldLink,
    FieldLinkKind,
    IntersectionOf,
    NamedClass,
    OpenValuePartition,
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% value partitions


class PropertyKind(OpenValuePartition):
    """
    Concept identifying a physical property kind.
    """

    CAPACITY = "http://aicor.knowledge/ontologies/physical-models.owl#Capacity"
    """
    How much material a container can hold.
    """

    DENSITY = "http://aicor.knowledge/ontologies/physical-models.owl#Density"
    """
    How much mass a material has per volume.
    """

    FRICTION_COEFFICIENT = (
        "http://aicor.knowledge/ontologies/physical-models.owl#FrictionCoefficient"
    )
    """
    How strongly two surfaces in contact resist sliding along each other.
    """

    GEOMETRY = "http://aicor.knowledge/ontologies/physical-models.owl#Geometry"
    """
    The shape and the size of a thing.
    """

    HEIGHT = "http://aicor.knowledge/ontologies/physical-models.owl#Height"
    """
    How tall a thing is, from its base to its top.
    """

    LOWER_POSITION_LIMIT = (
        "http://aicor.knowledge/ontologies/physical-models.owl#LowerPositionLimit"
    )
    """
    The smallest position a joint can reach.
    """

    MASS = "http://aicor.knowledge/ontologies/physical-models.owl#Mass"
    """
    How much matter a thing has.
    """

    OPENING_WIDTH = "http://aicor.knowledge/ontologies/physical-models.owl#OpeningWidth"
    """
    How far apart the fingers of a gripper are when it is fully open.
    """

    UPPER_POSITION_LIMIT = (
        "http://aicor.knowledge/ontologies/physical-models.owl#UpperPositionLimit"
    )
    """
    The largest position a joint can reach.
    """

    VISCOSITY = "http://aicor.knowledge/ontologies/physical-models.owl#Viscosity"
    """
    How much a fluid resists flowing.
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            PropertyKind.CAPACITY: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.DENSITY: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.FRICTION_COEFFICIENT: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.GEOMETRY: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.HEIGHT: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.LOWER_POSITION_LIMIT: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.MASS: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.OPENING_WIDTH: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.UPPER_POSITION_LIMIT: "http://aicor.knowledge/ontologies/physical-models.owl",
            PropertyKind.VISCOSITY: "http://aicor.knowledge/ontologies/physical-models.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class CapacityQuality(DescriptionEntity):
    """
    The capacity of a thing: how much material a container can hold.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#CapacityQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.VALUE,
                            value="http://qudt.org/vocab/quantitykind/Volume",
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#Capacity",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class DensityQuality(DescriptionEntity):
    """
    The density of a thing: how much mass a material has per volume.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#DensityQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.VALUE,
                            value="http://qudt.org/vocab/quantitykind/Density",
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#Density",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class HeightQuality(DescriptionEntity):
    """
    The height of a thing: how tall a thing is, from its base to its top.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#HeightQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.VALUE,
                            value="http://qudt.org/vocab/quantitykind/Length",
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#Height",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class LowerPositionLimitQuality(DescriptionEntity):
    """
    The lower position limit of a joint: the smallest angle a revolute joint, or the shortest extension a prismatic joint, can reach.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#LowerPositionLimitQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.SOME,
                            filler=EnumeratedClass(
                                members=(
                                    "http://qudt.org/vocab/quantitykind/PlaneAngle",
                                    "http://qudt.org/vocab/quantitykind/Length",
                                )
                            ),
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#LowerPositionLimit",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MassQuality(DescriptionEntity):
    """
    The mass of a thing: how much matter a thing has.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#MassQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.VALUE,
                            value="http://qudt.org/vocab/quantitykind/Mass",
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#Mass",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ModelArtifact(DescriptionEntity):
    """
    Reference to a solver, geometry asset or other external artifact; no download or execution is implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelArtifact",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#InformationObject",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#artifactIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#artifactVersion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    sha256: list[str] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/knowledge-context.owl#sha256",
            functional=False,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Sha256
    """

    artifact_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#artifactIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    External artifact identifier.
    """

    artifact_version: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#artifactVersion",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Version or content digest.
    """


@dataclass(eq=False, kw_only=True)
class ModelEquation(action_description_core.ActionComponent):
    """
    An equation of a model: its text, the notation the text is written in, the variable it determines and the variables it uses to do so.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelEquation",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#expressionLanguage",
                    quantifier=Quantifier.MAXIMUM,
                    cardinality=1,
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#expressionLanguage",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#expressionText",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#usesVariable",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable"
                    ),
                ),
            ),
            definition=None,
        )

    expression_language: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#expressionLanguage",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Language the expression or equation is written in.
    """

    determines_variable: ModelVariable | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#determinesVariable",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable",
        ).as_dict(),
    )
    """
    The variable whose value the equation gives from the variables it uses; for an equation of change, the variable whose change over time it gives.
    """

    expression_text: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#expressionText",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    The equation written out in the symbols of the variables it uses; it is read, never evaluated.
    """

    uses_variable: list[ModelVariable] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#usesVariable",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable",
        ).as_dict(),
    )
    """
    A variable the equation takes: one whose value it needs to give the variable it determines.
    """


@dataclass(eq=False, kw_only=True)
class ModelValidationRecord(action_description_core.EvidenceRecord):
    """
    Record linking a model to an external validation artifact and its stated scope. Not automatic acceptance.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelValidationRecord",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#validatesModel",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalModelSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#validationArtifactIRI",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#anyURI"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#validationScope",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    validates_model: PhysicalModelSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#validatesModel",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalModelSpecification",
        ).as_dict(),
    )
    """
    Model evaluated by the external artifact.
    """

    validation_artifact_iri: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#validationArtifactIRI",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#anyURI",
        ).as_dict(),
    )
    """
    External validation record or run identifier.
    """

    validation_scope: list[action_description_core.ApplicabilitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#validationScope",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
        ).as_dict(),
    )
    """
    Scope of the recorded evaluation.
    """


@dataclass(eq=False, kw_only=True)
class ModelVariable(action_description_core.ActionComponent):
    """
    A variable of a model, written by a symbol. It stands for one quantity of the action; a variable standing for none is something the model needs that the action does not name.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#parameter",
                    quantifier=Quantifier.ONLY,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#symbol",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
            ),
            definition=None,
        )

    parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#parameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Referenced parameter specification.
    """

    symbol: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#symbol",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    The symbol the variable is written by in equations; unique within a model.
    """


@dataclass(eq=False, kw_only=True)
class OpeningWidthQuality(DescriptionEntity):
    """
    The opening width of a gripper: how far apart its fingers are when it is fully open.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#OpeningWidthQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.VALUE,
                            value="http://qudt.org/vocab/quantitykind/Length",
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#OpeningWidth",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class PhysicalModelSpecification(action_description_core.PhysicalModelSpecification):
    """
    A model of what happens physically in an action: its variables, the equations relating them, what it assumes, where it applies and the causal mechanism it represents.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalModelSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#assumption",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#hasVariable",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable"
                    ),
                ),
            ),
            definition=None,
        )

    has_applicability: list[action_description_core.ApplicabilitySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasApplicability",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ApplicabilitySpecification",
        ).as_dict(),
    )
    """
    Domain of applicability, not a universal guarantee.
    """

    assumption: list[action_description_core.ConditionSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#assumption",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    What the mechanism or physical model takes for granted, such as the liquid flowing freely.
    """

    has_artifact: list[ModelArtifact] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#hasArtifact",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelArtifact",
        ).as_dict(),
    )
    """
    External implementation or geometry artifact.
    """

    has_equation: list[ModelEquation] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#hasEquation",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelEquation",
        ).as_dict(),
    )
    """
    An equation of the model.
    """

    has_variable: list[ModelVariable] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#hasVariable",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#ModelVariable",
        ).as_dict(),
    )
    """
    A variable of the model.
    """

    realizes_mechanism: list[causal_mechanisms.MechanismSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#realizesMechanism",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/causal-mechanisms.owl#MechanismSpecification",
        ).as_dict(),
    )
    """
    A mechanism of the causal view the model is meant to represent in equations; not a proof that it does.
    """


@dataclass(eq=False, kw_only=True)
class PhysicalPropertySpecification(action_description_core.ActionComponent):
    """
    A physical property of a thing of the action, of a kind, giving a quantity of the action its value. A description; no measured object is implied.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalPropertySpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#describesEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#propertyKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#PropertyKind"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#valueParameter",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    describes_entity: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#describesEntity",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    The thing of the action a physical property is a property of.
    """

    property_kind: PropertyKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#propertyKind",
            functional=True,
        ).as_dict(),
    )
    """
    The kind of physical property described, such as mass or viscosity.
    """

    value_parameter: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#valueParameter",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    The quantity of the action the property gives its value: the quantity is that property of that thing.
    """


@dataclass(eq=False, kw_only=True)
class SimulationStudySpecification(action_description_core.ActionComponent):
    """
    Description of a proposed simulation study, separate from evidence of an actual run.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#SimulationStudySpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#studiesModel",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalModelSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#testsOutcome",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#OutcomeSpecification"
                    ),
                ),
            ),
            definition=None,
        )

    studies_model: PhysicalModelSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#studiesModel",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalModelSpecification",
        ).as_dict(),
    )
    """
    Model proposed for study.
    """

    tests_outcome: conditions_outcomes.OutcomeSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#testsOutcome",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#OutcomeSpecification",
        ).as_dict(),
    )
    """
    Outcome to investigate.
    """


@dataclass(eq=False, kw_only=True)
class UpperPositionLimitQuality(DescriptionEntity):
    """
    The upper position limit of a joint: the largest angle a revolute joint, or the longest extension a prismatic joint, can reach.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#UpperPositionLimitQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.SOME,
                            filler=EnumeratedClass(
                                members=(
                                    "http://qudt.org/vocab/quantitykind/PlaneAngle",
                                    "http://qudt.org/vocab/quantitykind/Length",
                                )
                            ),
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#UpperPositionLimit",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class ViscosityQuality(DescriptionEntity):
    """
    The viscosity of a thing: how much a fluid resists flowing.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/physical-models.owl#ViscosityQuality",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasRegion",
                    quantifier=Quantifier.ONLY,
                    filler=PropertyRestriction(
                        property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasUnit",
                        quantifier=Quantifier.SOME,
                        filler=PropertyRestriction(
                            property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#hasQuantityKind",
                            quantifier=Quantifier.VALUE,
                            value="http://qudt.org/vocab/quantitykind/DynamicViscosity",
                        ),
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/physical-models.owl#Viscosity",
                ),
            ),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class DescribesEntityProperty(ObjectPropertyDescriptor):
    """
    The thing of the action a physical property is a property of.
    """


@dataclass(kw_only=True, eq=False)
class DeterminesVariableProperty(ObjectPropertyDescriptor):
    """
    The variable whose value the equation gives from the variables it uses; for an equation of change, the variable whose change over time it gives.
    """


@dataclass(kw_only=True, eq=False)
class HasArtifactProperty(ObjectPropertyDescriptor):
    """
    External implementation or geometry artifact.
    """


@dataclass(kw_only=True, eq=False)
class HasEquationProperty(ObjectPropertyDescriptor):
    """
    An equation of the model.
    """


@dataclass(kw_only=True, eq=False)
class HasPhysicalPropertyProperty(action_description_core.HasComponentProperty):
    """
    Property descriptions available to this action.
    """


@dataclass(kw_only=True, eq=False)
class HasSimulationStudyProperty(action_description_core.HasComponentProperty):
    """
    A simulation study proposed to obtain or test values of this action.
    """


@dataclass(kw_only=True, eq=False)
class HasVariableProperty(ObjectPropertyDescriptor):
    """
    A variable of the model.
    """


@dataclass(kw_only=True, eq=False)
class RealizesMechanismProperty(ObjectPropertyDescriptor):
    """
    A mechanism of the causal view the model is meant to represent in equations; not a proof that it does.
    """


@dataclass(kw_only=True, eq=False)
class StudiesModelProperty(ObjectPropertyDescriptor):
    """
    Model proposed for study.
    """


@dataclass(kw_only=True, eq=False)
class TestsOutcomeProperty(ObjectPropertyDescriptor):
    """
    Outcome to investigate.
    """


@dataclass(kw_only=True, eq=False)
class UsesVariableProperty(ObjectPropertyDescriptor):
    """
    A variable the equation takes: one whose value it needs to give the variable it determines.
    """


@dataclass(kw_only=True, eq=False)
class ValidatesModelProperty(ObjectPropertyDescriptor):
    """
    Model evaluated by the external artifact.
    """


@dataclass(kw_only=True, eq=False)
class ValidationScopeProperty(ObjectPropertyDescriptor):
    """
    Scope of the recorded evaluation.
    """


@dataclass(kw_only=True, eq=False)
class ValueParameterProperty(ObjectPropertyDescriptor):
    """
    The quantity of the action the property gives its value: the quantity is that property of that thing.
    """


# %% descriptor attachments

PhysicalModelSpecification.has_applicability = (
    action_description_core.HasApplicabilityProperty(
        domain=PhysicalModelSpecification, field_name="has_applicability"
    )
)
PhysicalModelSpecification.assumption = causal_mechanisms.AssumptionProperty(
    domain=PhysicalModelSpecification, field_name="assumption"
)
ModelVariable.parameter = conditions_outcomes.ParameterProperty(
    domain=ModelVariable, field_name="parameter"
)
PhysicalPropertySpecification.describes_entity = DescribesEntityProperty(
    domain=PhysicalPropertySpecification, field_name="describes_entity"
)
ModelEquation.determines_variable = DeterminesVariableProperty(
    domain=ModelEquation, field_name="determines_variable"
)
PhysicalModelSpecification.has_artifact = HasArtifactProperty(
    domain=PhysicalModelSpecification, field_name="has_artifact"
)
PhysicalModelSpecification.has_equation = HasEquationProperty(
    domain=PhysicalModelSpecification, field_name="has_equation"
)
action_description_core.ActionDescription.has_physical_property = (
    HasPhysicalPropertyProperty(
        domain=action_description_core.ActionDescription,
        field_name="has_physical_property",
    )
)
action_description_core.ActionDescription.has_simulation_study = (
    HasSimulationStudyProperty(
        domain=action_description_core.ActionDescription,
        field_name="has_simulation_study",
    )
)
PhysicalModelSpecification.has_variable = HasVariableProperty(
    domain=PhysicalModelSpecification, field_name="has_variable"
)
PhysicalModelSpecification.realizes_mechanism = RealizesMechanismProperty(
    domain=PhysicalModelSpecification, field_name="realizes_mechanism"
)
SimulationStudySpecification.studies_model = StudiesModelProperty(
    domain=SimulationStudySpecification, field_name="studies_model"
)
SimulationStudySpecification.tests_outcome = TestsOutcomeProperty(
    domain=SimulationStudySpecification, field_name="tests_outcome"
)
ModelEquation.uses_variable = UsesVariableProperty(
    domain=ModelEquation, field_name="uses_variable"
)
ModelValidationRecord.validates_model = ValidatesModelProperty(
    domain=ModelValidationRecord, field_name="validates_model"
)
ModelValidationRecord.validation_scope = ValidationScopeProperty(
    domain=ModelValidationRecord, field_name="validation_scope"
)
PhysicalPropertySpecification.value_parameter = ValueParameterProperty(
    domain=PhysicalPropertySpecification, field_name="value_parameter"
)
