"""
A mug slips while it is carried, and the cause lies in the pouring before.  What the two steps have to do with each other was said by Claude Sonnet 5.6 on 27 December 2026 and is in
``pour-and-carry.links.json``, unchanged.  So this needs neither a key nor a robot::

    python slipped_later.py
"""

from pathlib import Path

HERE = Path(__file__).parent

from kr_systems.knowledge_systems.causal import CausalSystem, compare  # noqa: E402

system = CausalSystem(learned=HERE / "pour-and-carry.json")
both = system.sequence(("Pouring", {"object": "milk carton", "contents": "milk", "goal": "mug"}), ("Carrying", {"object": "mug"}))

print("What a later step takes over from the earlier one:")
for each in both.mechanisms:
    if each.effect.name.startswith("carrying") and any(cause.name.startswith("pouring") for cause in each.causes):
        print(f"   {each}")

[time] = both.explain(pouring_stop_timing="late", pouring_goal_room="just enough", carrying_grip_force="light", carrying_object_dropped="yes")
print("\nThe mug was dropped. It had been poured too long, it had just enough room, and the grip was light. What of that was a cause?")
for each in time.causes_of("carrying_object_dropped"):
    if each.is_unusual and all(fact.variable.mechanism is None for fact in each.facts):
        print(f"   {each}")
print("\nWhat to do otherwise so that everything goes well:", *(f"\n   {each}" for each in time.remedies))

[soon] = system.model_of("Pouring").explain(tilt_speed="medium")
print("\nBefore pouring, what is worth finding out?", *(f"\n   {each}" for each in soon.open_questions))

lifting = CausalSystem().model_of("PickingUp")
for grip, damage in (("hard", "none"), ("hard", "none"), ("firm", "none")):
    compare(lifting, source="made up for this example", grip_force=grip, object_damage=damage, lift_result="comes away")
print("\nWhat three runs of picking up say by themselves:", *(f"\n   {each}" for each in lifting.strategies))
