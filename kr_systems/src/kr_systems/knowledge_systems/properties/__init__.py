"""
What is usual of the things in a household: how they look, what shape they have, what they consist of, what they are disposed to and what they
afford.  It depends on no other knowledge system, and only needs what all of them have in common, the modules at the root of ``kr_systems``, and KRROOD's entity query
language.
"""

from kr_systems.knowledge_systems.properties.actions import (
    ACTIONS,
    Action,
    Change,
    Cutting,
    Danger,
    MovingAndPickingUp,
    MovingAndPlacing,
    MovingAround,
    Navigating,
    Need,
    PickingUp,
    Placing,
    Pouring,
    Wiping,
    action_with,
)
from kr_systems.knowledge_systems.properties.advice import About, Advice
from kr_systems.knowledge_systems.properties.asking import Properties, in_use, use
from kr_systems.knowledge_systems.properties.dispositions import (
    DISPOSITIONS,
    Affordance,
    Alteration,
    BearingTraffic,
    Blockage,
    Breaking,
    Connectivity,
    Containment,
    Crushing,
    Disposition,
    Dividing,
    Emptying,
    Filling,
    Flowing,
    GettingHot,
    Grasping,
    HavingABlade,
    Hazard,
    Insertion,
    LettingItselfBeRubbed,
    Linkage,
    LyingUnderneath,
    RollingAway,
    Soaking,
    Spilling,
    Standing,
    StandingInTheWay,
    Support,
    Supporting,
    TakingUpDirt,
    ToppingOver,
    Wounding,
)
from kr_systems.knowledge_systems.properties.learning import Asking
from kr_systems.knowledge_systems.properties.materials import Material
from kr_systems.knowledge_systems.properties.models import Claude, Model, NoAnswer, NobodyThere, Prepared
from kr_systems.knowledge_systems.properties.predicates import *  # noqa: F403
from kr_systems.knowledge_systems.properties.property import Layer, Origin, Property
from kr_systems.knowledge_systems.properties.things import (
    Apple,
    Bottle,
    Bowl,
    Countertop,
    Floor,
    Furniture,
    Glass,
    Item,
    Liquid,
    Milk,
    MilkCarton,
    Mug,
    Paste,
    Plate,
    Pot,
    Powder,
    Spoon,
    Substance,
    Surface,
    Table,
    Thing,
    Vessel,
    Water,
)
from kr_systems.knowledge_systems.properties.values import (
    DOES_NOT_APPLY,
    NOT_KNOWN,
    Care,
    Colour,
    Density,
    Finish,
    Form,
    Length,
    Mass,
    Matter,
    NoSuchName,
    NotComparable,
    OpenAt,
    PropertyError,
    Ratio,
    Volume,
)
from kr_systems.knowledge_systems.properties.verbs import Affords, CanHarm, HasDisposition, IsA, Matches
