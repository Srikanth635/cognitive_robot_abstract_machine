"""
Command line: ``python -m kr_systems.knowledge_systems.frames "pour the milk into the bowl"`` shows the frames for an input.
``--world`` gives the believed world as JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kr_systems.knowledge_systems.frames.boundary.beliefs import Beliefs
from kr_systems.knowledge_systems.frames.boundary.files import read_json
from kr_systems.knowledge_systems.frames.boundary.inputs import WorldInput
from kr_systems.knowledge_systems.frames.commandline import (
    INPUTS,
    add_options,
    close_knowledge,
    make_reader,
    open_knowledge,
    run,
)
from kr_systems.knowledge_systems.frames.generator import FrameGenerator


def main() -> int:
    parser = argparse.ArgumentParser(prog="frames", description=__doc__)
    add_options(parser)
    parser.add_argument("--world", type=Path, help="JSON file with the believed world, by default an ordinary kitchen")
    parser.add_argument(
        "--network", action="store_true", help="show frames for everything in view, and not only for what matters"
    )
    parser.add_argument("--json", action="store_true", help="print the frames as JSON")
    arguments = parser.parse_args()

    knowledge, person = open_knowledge(arguments)
    generator = FrameGenerator(knowledge=knowledge, reader=make_reader(arguments), person=person)
    beliefs = Beliefs.from_data(read_json(arguments.world)) if arguments.world else None
    texts = arguments.text or ([""] if arguments.input == WorldInput.name else [])
    for text in texts:
        understanding = generator.understand(INPUTS[arguments.input](text), beliefs)
        representation = understanding.network() if arguments.network else understanding.representation()
        print(json.dumps(representation.to_data(), indent=2) if arguments.json else f"{representation}\n")
    generator.learn()
    close_knowledge(arguments, knowledge, beliefs.context if beliefs else "somewhere")
    return 0


if __name__ == "__main__":
    run(main)
