"""
What is usual of the things in a household: how they look, what shape they have, what they consist of, what they are disposed to and what they
afford.  It depends on no other knowledge system, and only needs what all of them have in common, ``knowledge_core``, and KRROOD's entity query
language.
"""

from .actions import (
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
from .advice import About, Advice
from .asking import Properties, in_use, use
from .dispositions import (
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
from .learning import Asking
from .materials import Material
from .models import Claude, Model, NoAnswer, NobodyThere, Prepared
from .predicates import *  # noqa: F403
from .property import Layer, Origin, Property
from .things import (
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
from .values import (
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
from .verbs import Affords, CanHarm, HasDisposition, IsA, Matches
