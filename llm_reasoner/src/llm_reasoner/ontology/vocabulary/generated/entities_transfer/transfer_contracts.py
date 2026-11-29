"""


Generated from ``transfer-contracts.ttl`` by ``python -m llm_reasoner.ontology.vocabulary.translation``. Regenerate rather than edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.patterns.classproperty import classproperty

from llm_reasoner.ontology.vocabulary.generated.core import action_description_core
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
    PropertyRestriction,
    PropertyTerm,
    Quantifier,
    UnionOf,
)

# %% classes


@dataclass(eq=False, kw_only=True)
class TransferContract(action_description_core.ActionComponent):
    """
    Binds transfer quantities to the source, destination and substance its description's roles name; intended transfer only.
    """

    @classproperty
    def term(cls) -> ClassTerm:
        return ClassTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#TransferContract",
            linked_terms=(),
            restrictions=(
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#deliveredAmount",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#spillAmount",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#spillTolerance",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#targetAmount",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification"
                    ),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#transferMode",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(iri="http://www.w3.org/2001/XMLSchema#string"),
                ),
                PropertyRestriction(
                    property_iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#transferredPortion",
                    quantifier=Quantifier.SOME,
                    filler=NamedClass(
                        iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification"
                    ),
                ),
            ),
            definition=None,
        )

    delivered_amount: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#deliveredAmount",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Delivered amount
    """

    spill_amount: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#spillAmount",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Spill amount
    """

    spill_tolerance: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#spillTolerance",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Spill tolerance
    """

    target_amount: action_description_core.ParameterSpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#targetAmount",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#ParameterSpecification",
        ).as_dict(),
    )
    """
    Target amount
    """

    transfer_mode: str | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#transferMode",
            functional=True,
            datatype_iri="http://www.w3.org/2001/XMLSchema#string",
        ).as_dict(),
    )
    """
    Transfer mode
    """

    transferred_portion: action_description_core.EntitySpecification | None = field(
        default=None,
        metadata=PropertyTerm(
            iri="http://aicor.knowledge/ontologies/transfer-contracts.owl#transferredPortion",
            functional=True,
            range_iri="http://aicor.knowledge/ontologies/action-description-core.owl#EntitySpecification",
        ).as_dict(),
    )
    """
    Transferred portion
    """


# %% property descriptors


@dataclass(kw_only=True, eq=False)
class DeliveredAmountProperty(ObjectPropertyDescriptor):
    """
    Delivered amount
    """


@dataclass(kw_only=True, eq=False)
class HasTransferContractProperty(action_description_core.HasComponentProperty):
    """
    The contract binding the transferred quantities to the source, destination and substance the description's roles name.
    """


@dataclass(kw_only=True, eq=False)
class SpillAmountProperty(ObjectPropertyDescriptor):
    """
    Spill amount
    """


@dataclass(kw_only=True, eq=False)
class SpillToleranceProperty(ObjectPropertyDescriptor):
    """
    Spill tolerance
    """


@dataclass(kw_only=True, eq=False)
class TargetAmountProperty(ObjectPropertyDescriptor):
    """
    Target amount
    """


@dataclass(kw_only=True, eq=False)
class TransferredPortionProperty(ObjectPropertyDescriptor):
    """
    Transferred portion
    """


# %% descriptor attachments

TransferContract.delivered_amount = DeliveredAmountProperty(
    domain=TransferContract, field_name="delivered_amount"
)
action_description_core.ActionDescription.has_transfer_contract = (
    HasTransferContractProperty(
        domain=action_description_core.ActionDescription,
        field_name="has_transfer_contract",
    )
)
TransferContract.spill_amount = SpillAmountProperty(
    domain=TransferContract, field_name="spill_amount"
)
TransferContract.spill_tolerance = SpillToleranceProperty(
    domain=TransferContract, field_name="spill_tolerance"
)
TransferContract.target_amount = TargetAmountProperty(
    domain=TransferContract, field_name="target_amount"
)
TransferContract.transferred_portion = TransferredPortionProperty(
    domain=TransferContract, field_name="transferred_portion"
)
