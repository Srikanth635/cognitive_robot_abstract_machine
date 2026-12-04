"""
Ask the inner world's sub-agent one question with a live model, over the PR2 in the
apartment, and print its answer, its trials and the tokens it used.

Run under the reasoner's interpreter with ``LLM_REASONER_ISAAC_PYTHON`` naming Isaac
Sim's interpreter and ``ANTHROPIC_API_KEY`` set.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from semantic_digital_twin.robots.pr2 import PR2

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.inner_world.hypothetical_world_process import (
    HypotheticalWorldProcess,
    IsaacInterpreter,
)
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.subagent import InnerWorldSubAgent
from llm_reasoner.inner_world.trials import ProcessTrialRunner, TrialReading
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup


def ask_inner_world(*, question: str, model: str) -> None:
    """
    Ask the question and print what came of it.

    :param question: The question, in words.
    :param model: The model the sub-agent's client asks.
    """
    world = Pr2InApartmentWithBowlAndCup().create_world()
    (robot,) = world.get_semantic_annotations_by_type(PR2)
    belief_state = BeliefState(world=world)
    mirror = IsaacMirror(believed_world=world, scene_directory=Path(tempfile.mkdtemp()))
    process = HypotheticalWorldProcess.launch(
        interpreter=IsaacInterpreter.from_environment()
    )
    client = AnthropicClient(model=model)
    try:
        process.wait_until_ready()
        runner = ProcessTrialRunner(processes=[process], mirror=mirror, robot=robot)
        subagent = InnerWorldSubAgent(
            belief_state=belief_state, runner=runner, client=client
        )
        answer = subagent.ask(question=question)
        print(json.dumps(answer.to_statement(), indent=2, default=str))
        reading = TrialReading(belief_state=belief_state)
        for trial in runner.trials:
            print(json.dumps(reading.summary(trial=trial), indent=2, default=str))
    finally:
        process.stop()
        mirror.stop()
        print(
            json.dumps(
                {
                    "model": model,
                    "turns": len(client.usage_per_turn),
                    "input_tokens": sum(
                        usage.input_tokens for usage in client.usage_per_turn
                    ),
                    "output_tokens": sum(
                        usage.output_tokens for usage in client.usage_per_turn
                    ),
                    "cache_read_input_tokens": sum(
                        usage.cache_read_input_tokens for usage in client.usage_per_turn
                    ),
                    "cache_creation_input_tokens": sum(
                        usage.cache_creation_input_tokens
                        for usage in client.usage_per_turn
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    ask_inner_world(question=sys.argv[1], model=sys.argv[2])
