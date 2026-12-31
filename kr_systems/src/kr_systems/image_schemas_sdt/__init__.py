"""
Looks in a semantic digital twin whether the image schemas of an event hold there, with CRAM's own predicates.  It changes nothing in CRAM.  To follow a plan of Coraplex
there is ``image_schemas_sdt.watching``, which is not imported here because it needs the executor of the plan.
"""

from .looking import WorldLooks
from .predicates import HoldsNow

__all__ = ["HoldsNow", "WorldLooks"]
