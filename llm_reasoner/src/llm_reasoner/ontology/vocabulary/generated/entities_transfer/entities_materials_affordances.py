"""


Generated from ``entities-materials-affordances.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
from llm_reasoner.ontology.vocabulary.generated.structure import conditions_outcomes
from llm_reasoner.ontology.vocabulary.generated.physics_control import physical_models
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


class MaterialKind(OpenValuePartition):
    """
    A kind of material a thing is made of, such as glass or wood.
    """

    CERAMIC = (
        "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Ceramic"
    )
    """
    Ceramic
    """

    GLASS = "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Glass"
    """
    Glass
    """

    METAL = "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Metal"
    """
    Metal
    """

    PAPER = "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Paper"
    """
    Paper
    """

    PLASTIC = (
        "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Plastic"
    )
    """
    Plastic
    """

    TEXTILE = (
        "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Textile"
    )
    """
    Textile
    """

    WOOD = "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Wood"
    """
    Wood
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            MaterialKind.CERAMIC: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialKind.GLASS: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialKind.METAL: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialKind.PAPER: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialKind.PLASTIC: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialKind.TEXTILE: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialKind.WOOD: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
        }[self]


class MaterialState(OpenValuePartition):
    """
    Described material state category.
    """

    GAS = "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Gas"
    """
    Gas
    """

    GRANULAR = (
        "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Granular"
    )
    """
    Granular
    """

    LIQUID = (
        "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Liquid"
    )
    """
    Liquid
    """

    SOLID = "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Solid"
    """
    Solid
    """

    UNKNOWN_STATE = "http://aicor.knowledge/ontologies/entities-materials-affordances.owl#UnknownState"
    """
    Unknown State
    """

    @property
    def declaring_ontology_iri(self) -> str:
        """
        Unlike :attr:`OpenValuePartition.declaring_ontology_iri`, names the ontology
        declaring each member.
        """
        return {
            MaterialState.GAS: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialState.GRANULAR: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialState.LIQUID: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialState.SOLID: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
            MaterialState.UNKNOWN_STATE: "http://aicor.knowledge/ontologies/entities-materials-affordances.owl",
        }[self]


# %% classes


@dataclass(eq=False, kw_only=True)
class AffordanceSpecification(action_description_core.ActionComponent):
    """
    Conditional action possibility relative to capability requirements and context.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#AffordanceSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/action-description-core.owl#requiresCapability",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#CapabilityRequirement"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#validWhen",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsActionKind",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ActionKind"
                    ),
                ),
            ),
            definition=None,
        )

    valid_when: action_description_core.ConditionSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/conditions-outcomes.owl#validWhen",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ConditionSpecification",
        ).as_dict(),
    )
    """
    Condition under which it is valid.
    """

    affords_action_kind: action_description_core.ActionKind | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsActionKind",
            functional=True,
        ).as_dict(),
    )
    """
    Affords Action Kind
    """


@dataclass(eq=False, kw_only=True)
class Disposition(DescriptionEntity):
    """
    A quality of a thing that is its ability to take part in some kind of action, such as holding material or flowing; the thing has it whether or not it ever does so.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Disposition",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Quality",
            ),
            restrictions=(),
            definition=None,
        )

    affords_task: list[action_description_core.ActionKind] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
            functional=False,
        ).as_dict(),
    )
    """
    A kind of action a thing with this disposition can take part in.
    """


@dataclass(eq=False, kw_only=True)
class Containment(Disposition):
    """
    The ability of a thing to hold material inside it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Containment",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/material-transfer.owl#Pouring",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Cuttability(Disposition):
    """
    The ability of a thing to be divided by a blade pressed or drawn through it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Cuttability",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/tool-interaction.owl#Cutting",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class EntityDescription(action_description_core.ActionComponent):
    """
    Record-scoped descriptive facet referencing a shared entity specification.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#EntityDescription",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/physical-models.owl#describesEntity",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    has_affordance: list[AffordanceSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#hasAffordance",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#AffordanceSpecification",
        ).as_dict(),
    )
    """
    Has Affordance
    """

    has_geometry: list[GeometrySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#hasGeometry",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#GeometrySpecification",
        ).as_dict(),
    )
    """
    Has Geometry
    """

    has_material: list[MaterialSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#hasMaterial",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#MaterialSpecification",
        ).as_dict(),
    )
    """
    Has Material
    """

    physical_property: list[physical_models.PhysicalPropertySpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#physicalProperty",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/physical-models.owl#PhysicalPropertySpecification",
        ).as_dict(),
    )
    """
    Physical Property
    """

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


@dataclass(eq=False, kw_only=True)
class Flowability(Disposition):
    """
    The ability of a material to flow, taking the shape of what holds it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Flowability",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/material-transfer.owl#Pouring",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class GeometrySpecification(action_description_core.ActionComponent):
    """
    Geometry description of an entity; a world entity's own geometry comes from the world.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#GeometrySpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )

    dimension_parameter: list[action_description_core.ParameterSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#dimensionParameter",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Dimension Parameter
    """

    has_opening: list[OpeningSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#hasOpening",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#OpeningSpecification",
        ).as_dict(),
    )
    """
    Has Opening
    """


@dataclass(eq=False, kw_only=True)
class Graspability(Disposition):
    """
    The ability of a thing to be held by a hand or a gripper closing on it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Graspability",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#GraspAcquisition",
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#PickingUp",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MaterialPortion(DescriptionEntity):
    """
    An amount of a material without boundaries of its own design, such as the milk in a cup.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#MaterialPortion",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Substance",
            ),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasQuality",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#DensityQuality"
                    ),
                ),
            ),
            definition=None,
        )

    has_quality: list[ExternalIndividual] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasQuality",
            functional=False,
        ).as_dict(),
    )
    """
    The linked ontology property http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasQuality.
    """


@dataclass(eq=False, kw_only=True)
class LiquidPortion(MaterialPortion):
    """
    A portion of a liquid material, such as the liquid a pouring transfers.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#LiquidPortion",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasQuality",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Flowability"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#hasQuality",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/physical-models.owl#ViscosityQuality"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#isClassifiedBy",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Liquid",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class MaterialSpecification(action_description_core.ActionComponent):
    """
    Intensional material/composition description; no actual material instance.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#MaterialSpecification",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#materialState",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#MaterialState"
                    ),
                ),
            ),
            definition=None,
        )

    constituent: list[MaterialSpecification] = field(
        default_factory=list,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#constituent",
            functional=False,
            range_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#MaterialSpecification",
        ).as_dict(),
    )
    """
    Constituent
    """

    material_state: MaterialState | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#materialState",
            functional=True,
        ).as_dict(),
    )
    """
    Material State
    """


@dataclass(eq=False, kw_only=True)
class Openability(Disposition):
    """
    The ability of a thing to be moved from closed to open, uncovering what it closes off.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Openability",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/articulated-mechanisms.owl#OpeningMechanism",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Opening(DescriptionEntity):
    """
    The place on a thing that material goes in and out through, such as the mouth of a cup.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Opening",
            linked_terms=(
                "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#PhysicalPlace",
            ),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class OpeningSpecification(GeometrySpecification):
    """
    Opening geometry; dimensions remain unspecified until provided.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#OpeningSpecification",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Perishability(Disposition):
    """
    The ability of a thing to spoil, such as food that goes bad unless it is kept cool.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Perishability",
            linked_terms=(),
            restrictions=(),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Support(Disposition):
    """
    The ability of a thing to bear other things placed on it, such as a table top or a shelf.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Support",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/object-manipulation.owl#Placing",
                ),
            ),
            definition=None,
        )


@dataclass(eq=False, kw_only=True)
class Wipeability(Disposition):
    """
    The ability of a surface to be cleaned by a cloth or sponge moved over it.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#Wipeability",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/entities-materials-affordances.owl#affordsTask",
                    quantifier=Quantifier.VALUE,
                    value="http://aicor.knowledge/ontologies/tool-interaction.owl#Wiping",
                ),
            ),
            definition=None,
        )


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class ConstituentProperty(ObjectPropertyDescriptor):
    """
    Constituent
    """


@dataclass(kw_only=True, eq=False)
class DimensionParameterProperty(ObjectPropertyDescriptor):
    """
    Dimension Parameter
    """


@dataclass(kw_only=True, eq=False)
class HandleOfProperty(ObjectPropertyDescriptor):
    """
    Handle of
    """


@dataclass(kw_only=True, eq=False)
class HasAffordanceProperty(ObjectPropertyDescriptor):
    """
    Has Affordance
    """


@dataclass(kw_only=True, eq=False)
class HasGeometryProperty(ObjectPropertyDescriptor):
    """
    Has Geometry
    """


@dataclass(kw_only=True, eq=False)
class HasMaterialProperty(ObjectPropertyDescriptor):
    """
    Has Material
    """


@dataclass(kw_only=True, eq=False)
class HasOpeningProperty(ObjectPropertyDescriptor):
    """
    Has Opening
    """


@dataclass(kw_only=True, eq=False)
class ManipulatorOfProperty(ObjectPropertyDescriptor):
    """
    Manipulator of
    """


@dataclass(kw_only=True, eq=False)
class PhysicalPropertyProperty(ObjectPropertyDescriptor):
    """
    Physical Property
    """


# %% descriptor attachments

AffordanceSpecification.valid_when = conditions_outcomes.ValidWhenProperty(
    domain=AffordanceSpecification, field_name="valid_when"
)
MaterialSpecification.constituent = ConstituentProperty(
    domain=MaterialSpecification, field_name="constituent"
)
GeometrySpecification.dimension_parameter = DimensionParameterProperty(
    domain=GeometrySpecification, field_name="dimension_parameter"
)
action_description_core.EntitySpecification.handle_of = HandleOfProperty(
    domain=action_description_core.EntitySpecification, field_name="handle_of"
)
EntityDescription.has_affordance = HasAffordanceProperty(
    domain=EntityDescription, field_name="has_affordance"
)
EntityDescription.has_geometry = HasGeometryProperty(
    domain=EntityDescription, field_name="has_geometry"
)
EntityDescription.has_material = HasMaterialProperty(
    domain=EntityDescription, field_name="has_material"
)
GeometrySpecification.has_opening = HasOpeningProperty(
    domain=GeometrySpecification, field_name="has_opening"
)
action_description_core.EntitySpecification.manipulator_of = ManipulatorOfProperty(
    domain=action_description_core.EntitySpecification, field_name="manipulator_of"
)
EntityDescription.physical_property = PhysicalPropertyProperty(
    domain=EntityDescription, field_name="physical_property"
)
EntityDescription.describes_entity = physical_models.DescribesEntityProperty(
    domain=EntityDescription, field_name="describes_entity"
)
