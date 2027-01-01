"""Something was spilled while pouring: what may have been the reason, what was it, and what to do otherwise.  It needs neither a robot nor a key."""

from krrood.entity_query_language.factories import a, cause, entity, variable  # noqa: E402

from kr_systems.knowledge_systems.causal import *  # noqa: E402, F403

system = CausalSystem()
pouring = system.model_of("PouringAction", object="milk carton", goal="mug")
print(pouring, "\n")

print("What if the carton is tilted fast?")
fast = pouring.what_if(tilt_speed="fast")
print("  ", *(f"{each};" for each in fast.facts if each.is_unusual), "\n")

print("Some milk was spilled, and nobody saw why. What may have been unusual?")
for time in pouring.explain(spilled_amount="some"):
    print("  ", " and ".join(str(each) for each in time.facts if each.is_unusual and each.known is Known.ASSUMED))

print("\nIt was tilted fast and poured from high up. What of that caused the spilling?")
[time] = pouring.explain(tilt_speed="fast", pour_height="high", spilled_amount="some")
fact, spilled = variable(Fact, time.facts), time.fact("spilled_amount")
for each in entity(fact).where(IsCauseOf(cause=fact, effect=spilled), IsObserved(fact=fact)).tolist():
    print("  ", each)

print("\nWhich change would have prevented the spilling, and which would have been enough for everything to go well?")
change = variable(Change, time.changes)
for each in entity(change).where(Prevents(change=change, effect=spilled)).tolist():
    print("  ", each, "" if each.is_enough else f"(but then {', '.join(map(str, each.after.failures))})")

try:
    from kr_systems.knowledge_systems.causal.circuits import backend_for, class_for
except ImportError:  # krrood-probabilistic is not there
    sys.exit()
print("\nCRAM's own causal query on picking up: what decides best whether the object comes away?")
lifting = system.model_of("PickUpAction")
tried = a(class_for(lifting))(grip_force=cause, object_weight=cause, lift_effort=cause)
tried.causes_effect(tried.lift_result == "comes away")
for each in backend_for(lifting, outcomes=["lift_result"]).rank_causes(expression=tried):
    print(f"   {each.cause_variable.name}: {each.effect_probability_given_region:.2f} of all cases at its best value")
