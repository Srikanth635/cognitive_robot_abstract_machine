"""
Which phase cannot start yet, and why: a mug is let go before it stands on the table.  It needs neither a robot nor a key.

Usage: python which_phase_waits.py
"""

from kr_systems.knowledge_systems.sensorimotor import HasBegun, Holds, Observation, Phase, SensorimotorSystem, advice, compare

from krrood.entity_query_language.factories import not_, set_of, variable, variable_from

system = SensorimotorSystem()
placing = system.expect("Placing", object="mug", support="table", hand="hand")

for each in placing.phases:
    print(f"{each.number}. {each.name}, said by {each.said_by}")
    print(f"   needs        {', '.join(map(str, each.preconditions))}")
    print(f"   motion       {each.motion}")
    print(f"   forces       {', '.join(map(str, each.forces))}")
    print(f"   subgoal      {each.subgoal}")
    print(f"   ends when    {each.ends_with}")
    print(f"   signals      {'; '.join(f'{one.sense}: {one.what}' for one in each.signals)}")
    print(f"   if missing   {each.if_missing}")


def waiting():
    phase = variable(Phase, placing.phases)
    needed = variable_from(phase.preconditions)
    for row in set_of(phase, needed).where(not_(HasBegun(phase=phase)), not_(Holds(condition=needed))).evaluate():
        yield row[phase], row[needed]


for title, seen in {
    "Before it begins": [],
    "The mug touches the table": [(True, "table", 1.0)],
    "The fingers leave the mug, and it never touched the table": [(False, "hand", 1.0)],
}.items():
    observed = [Observation(makes_contact=made, tracked_object="mug", with_object=other, at=at) for made, other, at in seen]
    compare(placing, observed, is_over="never" in title)
    print(f"\n{title}:")
    for phase, needed in waiting():
        source = needed.brought_about_by
        print(f"   {phase} cannot start yet: it needs that {needed}" + (f", which {source} brings about ({source.standing})" if source else ""))
    for line in advice(placing):
        print("   advice:", line)
