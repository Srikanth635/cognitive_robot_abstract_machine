"""
What every command line around the generator needs: whom to ask, and where to keep what was learned.
"""

from __future__ import annotations

import argparse
import copy
import sys
import typing
from pathlib import Path

from kr_systems.knowledge_systems.frames.asking.library import learn_library
from kr_systems.knowledge_systems.frames.boundary.inputs import (
    EventInput,
    Input,
    InstructionInput,
    ScenarioInput,
    TextInput,
    WorldInput,
)
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import FrameError
from kr_systems.knowledge_systems.frames.frame_classes.slots import Value
from kr_systems.knowledge_systems.frames.knowledge.base import KnowledgeBase
from kr_systems.knowledge_systems.frames.knowledge.completeness import Completeness, Filling
from kr_systems.knowledge_systems.frames.knowledge.conflicts import Conflict, Person
from kr_systems.knowledge_systems.frames.knowledge.describer import Describer
from kr_systems.knowledge_systems.frames.knowledge.doubting import Doubts, report
from kr_systems.knowledge_systems.frames.knowledge.explaining import explain
from kr_systems.knowledge_systems.frames.knowledge.queries import find
from kr_systems.knowledge_systems.frames.knowledge.settings import Settings
from kr_systems.knowledge_systems.frames.knowledge.upkeep import Upkeep
from kr_systems.knowledge_systems.frames.language.contracts import LanguageModel
from kr_systems.knowledge_systems.frames.language.models import (
    DEFAULT_MODEL,
    VOICES, Agreeing,
    Claude,
    Journal,
    Prepared,
    Recorded,
    summary,
)
from kr_systems.knowledge_systems.frames.reading.instructions import frame_name
from kr_systems.knowledge_systems.frames.reading.readers import InputReader, InTurn, ModelReader, PatternReader
from kr_systems.knowledge_systems.frames.writing.describers import ExampleDescriber, Lookalike, ModelDescriber, StepByStep
from kr_systems.knowledge_systems.frames.writing.library import household

INPUTS: dict[str, type[Input]] = {
    kind.name: kind for kind in (TextInput, InstructionInput, ScenarioInput, EventInput, WorldInput)
}


class ConsolePerson(Person):
    """Asks whoever sits at the terminal."""

    def __init__(self, knowledge: KnowledgeBase):
        self.knowledge = knowledge

    def answer(self, conflict: Conflict) -> Value | None:
        if conflict.is_yes_or_no:
            expected = bool
        else:
            expected = self.knowledge.value_type(self.knowledge.frame_class(conflict.kind), conflict.slot)
        unit = f" in {conflict.unit}" if conflict.unit else ""
        print(f"\n{conflict.question}")
        while text := input(f"{conflict.slot}{unit} (empty if unsure): ").strip():
            if expected is float:
                try:
                    return float(text)
                except ValueError:
                    print("Please give a number.")
            elif expected is bool:
                if text in ("yes", "no"):
                    return text == "yes"
                print("Please answer yes or no.")
            else:
                return frame_name(text)
        return None


def make_model(
    answers: Path | None, log: Path | None = None, voices: int = VOICES, name: str = DEFAULT_MODEL
) -> LanguageModel:
    """
    Claude, or its recorded answers as far as there are any.

    :param voices: how often it is asked the same at most, until most of its answers agree.
    :param name: which Claude model it is.
    """
    model = _make_model(answers, name)
    model = Journal(path=log, model=model) if log else model
    return Agreeing(model=model, voices=voices)


def _make_model(answers: Path | None, name: str) -> LanguageModel:
    try:
        import anthropic  # an optional dependency
    except ImportError:
        if not answers or not answers.exists():
            raise
        return Recorded(path=answers)
    claude = Claude(client=anthropic.Anthropic(), model=name)
    return Recorded(path=answers, model=claude) if answers else claude


def make_describer(
    name: str, answers: Path | None, log: Path | None = None, voices: int = VOICES, model: str = DEFAULT_MODEL
) -> Describer:
    match name:
        case "library":
            return household()
        case "lookalike":
            return Lookalike()
        case "examples":
            return ExampleDescriber()
        case "prepared":
            return StepByStep(model=Prepared())
        case "claude-at-once":
            return household(ModelDescriber(model=make_model(answers, log, voices, model), examines=True))
        case "claude-alone":
            return StepByStep(model=make_model(answers, log, voices, model), examines=True)
        case _:
            return household(StepByStep(model=make_model(answers, log, voices, model), examines=True))


def run(main: typing.Callable[[], int]) -> typing.NoReturn:
    """What cannot be helped, such as a damaged file, is said in a sentence."""
    try:
        sys.exit(main())
    except FrameError as problem:
        sys.exit(str(problem))


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("text", nargs="*", help="one or more inputs, each in quotes")
    parser.add_argument(
        "--as",
        dest="input",
        choices=list(INPUTS),
        default="text",
        help="what the text is, if that is not to be worked out",
    )
    parser.add_argument("--store", type=Path, help="JSON file that what was learned is loaded from and saved to")
    parser.add_argument("--ask", action="store_true", help="ask you about conflicts, instead of keeping them for later")
    parser.add_argument(
        "--explain", action="append", default=[], metavar="KIND[.SLOT]", help="show where values come from"
    )
    parser.add_argument(
        "--find",
        action="append",
        default=[],
        metavar="QUESTION",
        help="ask what is known, e.g. 'Vessel where width < 80' or 'actions that make Surface.clean true'",
    )
    parser.add_argument(
        "--enrich",
        action="append",
        default=[],
        metavar="FRAME",
        help="ask what else people know about something, and keep it as background",
    )
    parser.add_argument(
        "--fill",
        action="append",
        default=[],
        metavar="THING",
        help="ask about everything that is not known of a kind of thing yet, or, given a number, that many questions "
        "about whatever is met most",
    )
    parser.add_argument(
        "--missing",
        nargs="?",
        action="append",
        default=[],
        const=None,
        metavar="FRAME",
        help="show what a frame still lacks, or in a line each what all things lack",
    )
    parser.add_argument(
        "--doubts",
        nargs="?",
        action="append",
        default=[],
        const=None,
        metavar="FRAME",
        help="list what a person should look at, because it is unlike similar things: of one frame, or of all that is known or in "
        "the library",
    )
    parser.add_argument("--history", action="store_true", help="show every change of the knowledge base")
    parser.add_argument(
        "--look-after", action="store_true", help="merge frames that say the same, and split those that cover two cases"
    )
    parser.add_argument(
        "--describer",
        choices=["library", "claude", "claude-at-once", "claude-alone", "lookalike", "examples", "prepared"],
        default="library",
        help="who describes unknown things, actions and events; library is what was written by hand for households; "
        "claude is asked about what is not in there, in short questions, claude-at-once in a single long one, and "
        "claude-alone about everything; the others are for trying things out: lookalike only borrows from similar "
        "things, examples reads a few hand-written ones, and prepared a file of hand-written answers",
    )
    parser.add_argument(
        "--reader",
        choices=["patterns", "claude", "both"],
        default="patterns",
        help="who works out what a text means; with both, claude is asked only if the patterns do not fit all of it",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="which Claude model is asked, e.g. claude-haiku-5-5; default %(default)s"
    )
    parser.add_argument("--answers", type=Path, help="JSON file to keep Claude's answers in, and to repeat them from")
    parser.add_argument(
        "--voices",
        type=int,
        default=VOICES,
        help="how often Claude is asked for the same frame at most, until more than half of its answers agree in what "
        "matters; 1 takes its first word",
    )
    parser.add_argument("--log", type=Path, help="file that every call to Claude is written to, one line of JSON each")
    parser.add_argument("--settings", type=Path, help="JSON file with thresholds that are to be different")


def make_reader(arguments: argparse.Namespace) -> InputReader:
    if arguments.reader == "patterns":
        return PatternReader()
    reader = ModelReader(model=make_model(arguments.answers, arguments.log, arguments.voices, arguments.model))
    return reader if arguments.reader == "claude" else InTurn(readers=(PatternReader(), reader))


def open_knowledge(arguments: argparse.Namespace) -> tuple[KnowledgeBase, Person | None]:
    """The knowledge base, with its open questions answered if there is somebody to ask."""
    describer = make_describer(arguments.describer, arguments.answers, arguments.log, arguments.voices, arguments.model)
    settings = Settings.load(arguments.settings) if arguments.settings else Settings()
    if arguments.store and arguments.store.exists():
        knowledge = KnowledgeBase.load(arguments.store, describer, settings)
    else:
        knowledge = KnowledgeBase(describer=describer, settings=settings)
    person = ConsolePerson(knowledge) if arguments.ask else None
    for conflict in list(knowledge.conflicts) if person else []:
        if (value := person.answer(conflict)) is not None:
            knowledge.settle(conflict, value)
    return knowledge, person


def doubts_about(knowledge: KnowledgeBase, name: str | None) -> str:
    """What a person should look at.  The library is taken into a copy, so that what is stored does not grow by the question."""
    everything = copy.deepcopy(knowledge)
    learn_library(everything)
    if name is None:
        return report(Doubts(everything).all())
    if not everything.knows(name):
        return f"There is no thing {name}."
    return report(Doubts(everything).of(everything.kind(name)))


def close_knowledge(arguments: argparse.Namespace, knowledge: KnowledgeBase, context: str) -> None:
    """Explain what was asked for, show what is open, and save."""
    if arguments.look_after:
        done = Upkeep(knowledge=knowledge).look_after()
        print("\n".join(["Looked after the knowledge base:", *(f"  {line}" for line in done or ["nothing to do"]), ""]))
    for frame in arguments.enrich:
        print(f"New background of {frame}: {', '.join(knowledge.enrich(frame)) or 'nothing'}\n")
    for wanted in arguments.fill:
        kind, most = (None, int(wanted)) if wanted.isdecimal() else (wanted, None)
        done = Filling(knowledge=knowledge).fill(kind, most)
        print("\n".join(["Asked for what was missing:", *(f"  {line}" for line in done or ["nothing"]), ""]))
    for name in arguments.missing:
        print(Completeness(knowledge=knowledge).report(name) + "\n")
    for name in arguments.doubts:
        print(doubts_about(knowledge, name) + "\n")
    for question in arguments.find:
        try:
            answer = ", ".join(find(knowledge, question, context)) or "nothing"
        except FrameError as problem:
            answer = str(problem)
        print(f"{question}: {answer}\n")
    if arguments.history:
        print("\n".join(["History:", *(f"  {entry}" for entry in knowledge.history), ""]))
    for path in arguments.explain:
        print(explain(knowledge, path, context) + "\n")
    if knowledge.conflicts:
        print("Open questions for a person:")
        for conflict in knowledge.conflicts:
            print(f"  {conflict.question}")
    if arguments.store:
        knowledge.save(arguments.store)
    if arguments.log and arguments.log.exists():
        print(summary(arguments.log))
