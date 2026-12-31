"""
Shows any frame in the knowledge base with where its contents come from.
"""

from __future__ import annotations

from collections.abc import Iterator

from kr_systems.knowledge_systems.frames.frame_classes.actions import Action
from kr_systems.knowledge_systems.frames.frame_classes.events import EventDescription
from kr_systems.knowledge_systems.frames.frame_classes.generated import GeneratedAction, GeneratedExpectation
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import Scenario, SetTable
from kr_systems.knowledge_systems.frames.frame_classes.scenes import Scene
from kr_systems.knowledge_systems.frames.frame_classes.sides import OUTLINE, SIDES, seen_in
from kr_systems.knowledge_systems.frames.frame_classes.slots import accepted_kind, own_slots
from kr_systems.knowledge_systems.frames.frame_classes.states import StateDescription
from kr_systems.knowledge_systems.frames.frame_classes.transitions import AFTER, BEFORE, Snapshot, Transition
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.checks import role_kinds
from kr_systems.knowledge_systems.frames.knowledge.suitability import suited_for
from kr_systems.knowledge_systems.frames.knowledge.usage import BACKGROUND, use_of


def explain(knowledge: KnowledgeBase, path: str, context: str) -> str:
    """What is known about a frame or one of its slots, where that comes from, and how the frame changed."""
    name, _, slot = path.partition(".")
    name = knowledge.canonical(name)
    lines = [_explain(knowledge, f"{name}.{slot}" if slot else name, context)]
    names = [name, *(old for old, new in knowledge.aliases.items() if new == name)]
    if not slot:
        lines += _background(knowledge, name, context)
    if len(names) > 1:
        lines.append(f"  also called {', '.join(names[1:])}")
    if not slot and (changes := [entry for entry in knowledge.history if entry.frame in names]):
        lines += ["  history", *(f"    {entry}" for entry in changes)]
    return "\n".join(lines)


def _background(knowledge: KnowledgeBase, name: str, context: str) -> list[str]:
    """What is known of it besides, with who said so and what has come to read it."""
    try:
        frame = knowledge.any_frame(name)
    except KeyError:
        return []
    lines = []
    for slot_name, reasoned in knowledge.reasoned_slots(frame, context).items():
        if reasoned.slot.is_background:
            readers = use_of(knowledge, name, slot_name)
            used = "" if readers == BACKGROUND else f", read by {readers}"
            lines.append(f"    {slot_name} = {reasoned.slot.describe(reasoned.slot.typical)}{used}")
            lines += [f"        {reason}" for reason in reasoned.reasons]
    return ["  background, which nothing has to use", *lines] if lines else []


def _explain(knowledge: KnowledgeBase, path: str, context: str) -> str:
    name, _, slot = path.partition(".")
    if knowledge.knows_action(name) and not slot:
        return explain_action(knowledge, knowledge.action(name))
    if slot and not knowledge.knows(name) and (found := _explain_slot(knowledge, name, slot, context)):
        return found
    if (found := seen_in(name)) and knowledge.knows(found[0]):
        return explain_view(knowledge, *found, context)
    if name in knowledge.events:
        return explain_event(knowledge, knowledge.events[name])
    if name == "Similarities":
        return "\n".join(["Similarities: which frame to try next", *(f"  {link}" for link in knowledge.similarities)])
    if scene := knowledge.scenes.get(name):
        return explain_scene(knowledge, scene, context)
    if scenario := next((s for s in knowledge.scenarios if s.__name__ == name), None):
        return explain_scenario(scenario)
    if state := next((s for s in knowledge.states.values() if s.class_name == name), None):
        return explain_state(knowledge, state, context)
    if name in knowledge.situations:
        return explain_situation(knowledge, name, context)
    if name in knowledge.stories:
        return explain_story(knowledge, name, context)
    if found := explain_snapshot(knowledge, path):
        return found
    if not knowledge.knows(name) or (slot and slot not in knowledge.slots(knowledge.kind(name))):
        return f"There is no {path}."
    kind = knowledge.kind(name)
    status = f"{knowledge.origin(kind).value}{', provisional' if knowledge.is_provisional(name) else ''}"
    lines = [f"{' < '.join(k.__name__ for k in kind.lineage())} ({status}): {kind.description()}"]
    if slot == "" and name in knowledge.learned_kinds and (formerly := knowledge.learned_kinds[name].formerly):
        lines.append(f"  was first taken for a kind of {', then '.join(formerly)}")
    for slot_name, reasoned in knowledge.reasoned_slots(kind, context).items():
        if slot == slot_name or slot == "" and not reasoned.slot.is_background:
            lines.append(f"  {slot_name} = {reasoned.slot.describe(reasoned.slot.typical)}")
            lines += [f"      {reason}" for reason in reasoned.reasons]
    return "\n".join(lines)


def _explain_slot(knowledge: KnowledgeBase, name: str, slot: str, context: str) -> str | None:
    """One slot of a frame that is no thing, such as an action or a room."""
    try:
        reasoned = knowledge.reasoned_slots(knowledge.any_frame(name), context)[slot]
    except KeyError:
        return None
    lines = [f"{name}.{slot} = {reasoned.slot.describe(reasoned.slot.typical)}"]
    return "\n".join([*lines, *(f"    {reason}" for reason in reasoned.reasons)])


def explain_scene(knowledge: KnowledgeBase, scene: type[Scene], context: str) -> str:
    lines = [f"{scene.__name__}: {scene.description()}", "  usual surfaces, and what is usually kept there"]
    for surface, confidence in scene.usual_surfaces.items():
        contents = ", ".join(f"{n} ({c:.2f})" for n, c in knowledge.usual_contents(surface, context).items())
        lines.append(f"    {surface} ({confidence:.2f}): {contents or 'nothing known'}")
    lines += [f"  {kind} belongs on the {surface}" for kind, surface in scene.storage.items()]
    return "\n".join(lines)


def explain_scenario(scenario: type[Scenario]) -> str:
    lines = [f"{' < '.join(k.__name__ for k in scenario.lineage())}: {scenario.description()}"]
    for kind in reversed(scenario.lineage()):
        lines += [f"  {slot.name} = {slot}" for slot in own_slots(kind).values()]
    if issubclass(scenario, SetTable):
        lines.append(f"  for each person, {scenario.setting.__name__}: {scenario.setting.description()}")
        lines += [f"    {position}: {kind}" for position, kind in scenario.setting.layout.items()]
        lines.append(f"  shared: {', '.join(scenario.shared)}")
    return "\n".join(lines)


def explain_state(knowledge: KnowledgeBase, state: StateDescription, context: str) -> str:
    frame = knowledge.state_or_new(state.word)
    lines = [f"{' < '.join(k.__name__ for k in frame.lineage())} ({state.origin}): {state.summary}"]
    filled_by = {slot.name: slot.filled_by for slot in frame.described_by.slots if slot.filled_by}
    for name, reasoned in knowledge.reasoned_slots(frame, context).items():
        if reasoned.slot.is_background:
            continue
        where = f", or where there are {filled_by[name]}" if name in filled_by else ""
        lines.append(f"  {name} = {reasoned.slot.describe(reasoned.slot.typical)}{where}")
        lines += [f"      {reason}" for reason in reasoned.reasons]
    for rule in frame.described_by.rules:
        given = f" if {rule.given}" if rule.given else ""
        repair = f", else {rule.expectation.otherwise}" if rule.expectation.otherwise else ""
        partner = f" and every {rule.partner}, the partner" if rule.partner else ""
        lines.append(
            f"  for every {rule.kind}{partner}{given}: {rule.expectation} ({rule.expectation.condition}){repair}"
        )
    return "\n".join(lines)


def explain_situation(knowledge: KnowledgeBase, name: str, context: str) -> str:
    frame = knowledge.situation(name)
    described = frame.described_by
    lineage = " < ".join(kind.__name__ for kind in frame.lineage())
    lines = [f"{lineage} ({described.origin}): {described.summary}"]
    for slot_name, reasoned in knowledge.reasoned_slots(frame, context).items():
        if reasoned.slot.is_background:
            continue
        if terminal := frame.terminals.get(slot_name):
            place = f" on or at a {terminal.place}" if terminal.place else ""
            given = f", if {terminal.given}" if terminal.given else ""
            lines.append(f"  {slot_name}: {terminal.in_words(bool(reasoned.slot.typical))}")
            lines.append(f"      filled by any {terminal.kind}{place}{given}")
        else:
            lines.append(f"  {slot_name} = {reasoned.slot.describe(reasoned.slot.typical)}")
        lines += [f"      {reason}" for reason in reasoned.reasons]
    for relation in frame.relations:
        lines.append(f"  belonging together: {relation.condition}, or else {relation.if_apart}")
    if described.aims:
        lines.append(f"  usually wanted then: {', '.join(described.aims)}")
    return "\n".join(lines)


def explain_story(knowledge: KnowledgeBase, name: str, context: str) -> str:
    frame = knowledge.story(name)
    described = frame.described_by
    lineage = " < ".join(kind.__name__ for kind in frame.lineage())
    lines = [f"{lineage} ({described.origin}): {described.summary}", "  stages, in this order"]
    slots = knowledge.reasoned_slots(frame, context)
    for stage in described.stages:
        lines.append(f"    {stage.name}: {stage.frame}")
        lines += [f"        {reason}" for reason in slots[stage.name].reasons]
    for role in described.roles:
        where = [f"{s.name}.{c.terminal}" for s in described.stages for c in s.shares if c.role == role.name]
        lines.append(f"  the same {role.kind}, {role.name}: {', '.join(where)}")
    return "\n".join(lines)


def explain_view(knowledge: KnowledgeBase, kind: str, side: str, context: str) -> str:
    """What a kind of thing looks like from one side, what it shares with the frame of the thing, and what it hides."""
    view = knowledge.viewing.view(kind, side)
    lines = [f"{' < '.join(k.__name__ for k in view.lineage())}: {view.description()}"]
    outline = knowledge.reasoned_slots(view, context)[OUTLINE]
    lines.append(f"  {OUTLINE} = {outline.slot}")
    lines += [f"      {reason}" for reason in outline.reasons]
    lines.append(f"  everything else is that of {kind}, except for what cannot be told: {', '.join(view.hides)}")
    if view.may_hide:
        lines.append(f"  there although it is not seen, now and then: {', '.join(view.may_hide)}")
    lines += [f"  {knowledge.viewing.turn(kind, {}, other, context)}" for other in SIDES if other != side]
    return "\n".join(lines)


def explain_action(knowledge: KnowledgeBase, action: type[Action]) -> str:
    origin, trial = knowledge.origin(action).value, ", provisional" if knowledge.is_provisional(action.__name__) else ""
    lines = [f"{' < '.join(k.__name__ for k in action.lineage())} ({origin}{trial}): {action.description()}"]
    if (known := knowledge.learned_actions.get(action.__name__)) and known.formerly:
        lines.append(f"  was first taken for a kind of {', then '.join(known.formerly)}")
    lines.append("  roles")
    slots, suited = knowledge.slots(action), suited_for(knowledge, action)
    for role, kind in role_kinds(action).items():
        usually = f", usually {slots[role]}" if role in slots else ""
        of_use = f", of use is {suited[role]}" if role in suited and str(suited[role]) != kind.__name__ else ""
        lines.append(f"    {role}: {kind.__name__}{of_use}{usually}")
    for role, whole in action.part_roles.items():
        lines.append(f"    {role}: {accepted_kind(action, role).__name__}, a part of the {whole}")
    if numbers := [n for n, slot in slots.items() if n not in role_kinds(action) and not slot.is_background]:
        lines.append("  typical measures")
    for name in numbers:
        lines.append(f"    {name} = {slots[name].describe(slots[name].typical)}")
        lines += [f"        {reason}" for reason in knowledge.reasoned_slots(action)[name].reasons]
    described = action.described_by if issubclass(action, GeneratedAction) else None
    if expectations := knowledge.expectations(action):
        lines.append("  expects")
    for expectation in expectations:
        repair = getattr(expectation, "otherwise", None) if described else None
        text = expectation.condition if isinstance(expectation, GeneratedExpectation) else str(expectation)
        lines.append(f"    {text}{f', else {repair}' if repair else ''}")
    if described:
        lines.append("  usually done like this")
        if action.is_general:
            ways = ", ".join(way.__name__ for way in knowledge.ways_to_do(action))
            lines.append(f"    nothing by itself. Ways to do it: {ways or 'none known'}")
        for step in described.steps:
            lines.append(f"    {step}")
    return "\n".join([*lines, *_both_frames(knowledge, action.__name__, knowledge.transition(action))])


def explain_snapshot(knowledge: KnowledgeBase, name: str) -> str | None:
    """The frame before an action or event, or the one after it, on its own."""
    moment = next((m for m in (BEFORE, AFTER) if name.startswith(m)), None)
    of = knowledge.canonical(name.removeprefix(moment)) if moment else ""
    if knowledge.knows_action(of):
        transition = knowledge.transition(knowledge.action(of))
    elif of in knowledge.events:
        transition = knowledge.events[of].transition
    else:
        return None
    snapshot = transition.before if moment == BEFORE else transition.after
    lines = [f"{' < '.join(snapshot.lineage)}: how things are {moment.lower()} {of}"]
    return "\n".join([*lines, *_aspects(knowledge, of, snapshot, is_after=moment == AFTER)])


def _aspects(knowledge: KnowledgeBase, of: str, snapshot: Snapshot, is_after: bool) -> Iterator[str]:
    for aspect in snapshot.aspects:
        kept = is_after and aspect.holds == aspect.slot
        yield f"    {f'{aspect.slot} is as before' if kept else aspect}"
    for possibility in snapshot.possible:
        chances = ", ".join(f"{c.kind} {c.confidence:.2f}" for c in possibility.chances)
        given = f", if {possibility.given}" if possibility.given else ""
        yield f"    {possibility.slot} may be {possibility.becomes} ({chances}){given}"


def _both_frames(knowledge: KnowledgeBase, of: str, transition: Transition) -> list[str]:
    lines = [f"  before it: {transition.before.name}", *_aspects(knowledge, of, transition.before, is_after=False)]
    lines += [f"  after it: {transition.after.name}", *_aspects(knowledge, of, transition.after, is_after=True)]
    return [*lines, "  so it changes", *(f"    {effect}" for effect in transition.changes)]


def explain_event(knowledge: KnowledgeBase, event: EventDescription) -> str:
    lines = [f"{event.name} < Event ({event.origin}): {event.summary}", "  roles"]
    for role in event.roles:
        usually = f", usually {role.typical} ({role.confidence:.2f})" if role.typical else ""
        lines.append(f"    {role.name}: {role.kind}{usually}")
    lines.append("    origin: Surface, where the target was")
    lines += _both_frames(knowledge, event.name, event.transition)
    if event.expectations:
        lines += ["  afterwards people want", *(f"    {x.condition}, else {x.otherwise}" for x in event.expectations)]
    return "\n".join(lines)
