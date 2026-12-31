"""
Runs the real Anthropic SDK against a local server with prepared answers, so the request
format and the reading of answers are exercised without calling the API.
"""

import http.server
import json
import threading

import pytest

from kr_systems.knowledge_systems.frames import Claude, ExampleDescriber, KnowledgeBase, Lookalike, ModelDescriber
from kr_systems.knowledge_systems.frames.frame_classes.entities import Cup, Item
from kr_systems.knowledge_systems.frames.frame_classes.exceptions import DescriberError
from kr_systems.knowledge_systems.frames.frame_classes.records import pack
from kr_systems.knowledge_systems.frames.frame_classes.scenarios import SetTable
from kr_systems.knowledge_systems.frames.knowledge.base import Origin

anthropic = pytest.importorskip("anthropic")


def answer(*defaults, parent="Cup", between=None):
    return {
        "parent": parent,
        "between": between,
        "summary": "A light throwaway cup.",
        "serves": ["drinking"],
        "defaults": [
            {"slot": s, "value": v, "confidence": c, "because": "it is made of paper", "others": []}
            for s, v, c in defaults
        ],
        "parts": [],
        "traits": [],
    }


GOOD = answer(("weight", 0.01, 0.8), ("location", "Countertop", 0.5), ("has_handle", False, 0.9))


TOO_LARGE = {"type": "error", "error": {"type": "invalid_request_error", "message": "The compiled grammar is too large."}}


def said(text, stop_reason, is_code):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": f"```json\n{text}\n```" if is_code else text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


@pytest.fixture
def claude():
    """A function that starts a server with the given answers and returns a describer."""
    servers = []

    def start(*answers, stop_reason="end_turn", enforces=True):
        remaining, requests = list(answers), []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                is_refused = not enforces and "format" in requests[-1]["output_config"]
                reply = TOO_LARGE if is_refused else said(json.dumps(remaining.pop(0)), stop_reason, is_code=not enforces)
                data = json.dumps(reply).encode()
                self.send_response(400 if is_refused else 200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *arguments):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = anthropic.Anthropic(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}")
        return KnowledgeBase(describer=ModelDescriber(model=Claude(client=client))), requests

    yield start
    for server in servers:
        server.shutdown()


def test_description_becomes_a_class(claude):
    knowledge, requests = claude(GOOD)
    paper_cup = knowledge.kind_or_new("PaperCup", Item)
    assert paper_cup.__base__ is Cup and paper_cup().weight == 0.01
    assert knowledge.origin(paper_cup) is Origin.MODEL and not knowledge.is_provisional("PaperCup")
    assert knowledge.slots(paper_cup)["location"].typical == "Countertop"
    assert requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert "Cup (Vessel)" in requests[0]["messages"][0]["content"]


def test_bad_values_are_sent_back(claude):
    knowledge, requests = claude(answer(("weight", "light", 0.5), ("location", "Balcony", 0.5)), GOOD)
    knowledge.kind_or_new("PaperCup", Item)
    complaint = requests[1]["messages"][0]["content"]
    assert "weight must be a float" in complaint and "Balcony is not a known surface" in complaint


def test_least_and_most_of_what_is_no_number_are_left_out(claude):
    said = answer(("weight", 0.01, 0.8), ("has_handle", False, 0.9))
    said["defaults"][1] |= {"least": 0, "most": 1}
    knowledge, requests = claude(said)
    [description] = knowledge.describer.describe(knowledge, "PaperCup", Item)
    assert description.defaults["has_handle"].least is None and len(requests) == 1


def test_gives_up_after_three_attempts(claude):
    knowledge, _ = claude(*[answer(("weight", -1, 0.5))] * 3)
    with pytest.raises(DescriberError, match="must be positive"):
        knowledge.describer.describe(knowledge, "PaperCup", Item)


def test_unusable_answer_is_reported(claude):
    knowledge, requests = claude(GOOD, GOOD, GOOD, stop_reason="schema_enforcement_failed")
    with pytest.raises(DescriberError, match="schema_enforcement_failed"):
        knowledge.describer.describe(knowledge, "PaperCup", Item)
    assert len(requests) == 3  # sending it again can help


def test_a_refusal_is_not_asked_again(claude):
    knowledge, requests = claude(GOOD, stop_reason="refusal")
    with pytest.raises(DescriberError, match="refusal"):
        knowledge.describer.describe(knowledge, "PaperCup", Item)
    assert len(requests) == 1


def test_haiku_is_asked_without_a_fallback(claude):
    knowledge, requests = claude(GOOD, GOOD)
    knowledge.describer.model.model = "claude-sonnet-5-6"
    knowledge.describer.describe(knowledge, "PaperCup", Item)
    knowledge.describer.model.model = "claude-haiku-5-5"
    knowledge.describer.describe(knowledge, "PaperCup", Item)
    assert requests[0]["fallbacks"] == "default"
    assert requests[1]["model"] == "claude-haiku-5-5" and "fallbacks" not in requests[1]


def test_a_form_that_is_too_large_is_written_into_the_question(claude):
    knowledge, requests = claude(GOOD, GOOD, enforces=False)
    for _ in range(2):
        [description] = knowledge.describer.describe(knowledge, "PaperCup", Item)
        assert description.defaults["weight"].value == 0.01
    assert ["format" in request["output_config"] for request in requests] == [True, False, False]
    assert "JSON schema" in requests[1]["messages"][0]["content"]


# Actions -----------------------------------------------------------------------------


def wiping(**changes):
    description = next(d for d in ExampleDescriber()._actions if d.name == "Wiping")
    data = pack(description) | changes
    del data["origin"], data["formerly"]
    return {"actions": [data]}


def test_an_action_is_described_checked_and_marked_as_the_models(claude):
    knowledge, requests = claude(wiping(steps=[]), wiping())
    action = knowledge.action_or_new("Wiping", instruction="wipe the table")
    assert knowledge.origin(action) is Origin.MODEL
    first, second = (r["messages"][0]["content"] for r in requests)
    assert "wipe the table" in first and "- PickingUp(robot: Robot" in first
    assert "There must be at least one step." in second
    schema = requests[0]["output_config"]["format"]["schema"]["properties"]["actions"]["items"]
    assert "origin" not in schema["properties"] and "parent" in schema["properties"]


def test_an_action_that_stays_wrong_is_not_learned(claude):
    knowledge, _ = claude(*[wiping(steps=[])] * 3)
    with pytest.raises(DescriberError, match="at least one step"):
        knowledge.action_or_new("Wiping")
    assert not knowledge.knows_action("Wiping")


def test_a_role_left_open_is_filled(claude):
    knowledge, requests = claude({"filler": "MilkCarton"})
    for description in ExampleDescriber().describe_action(knowledge, "Pouring", None, None):
        knowledge.learn_action(description)
    given = {"substance": "Milk", "target": "Bowl"}
    for _ in range(2):  # the second time from what was stored
        filler = knowledge.usual_filler(knowledge.action("Pouring"), "source", given, "pour the milk into the bowl")
        assert filler == "MilkCarton"
    assert len(requests) == 1


# End states and looks ----------------------------------------------------------------


def dinner(**changes):
    data = pack(ExampleDescriber()._scenarios["dinner"]) | changes
    del data["origin"]
    return data


def test_a_table_is_described_checked_and_remembered(claude):
    knowledge, requests = claude(dinner(shared=["Sink"]), dinner())
    table = knowledge.scenario(SetTable, "dinner")
    assert table.setting.layout["left"] == "Fork" and knowledge.learned_scenarios["dinner"].origin == "model"
    assert knowledge.scenario(SetTable, "dinner") is table and len(requests) == 2
    first, second = (r["messages"][0]["content"] for r in requests)
    assert "breakfast: each person" in first and "Sink is nothing that can be put on a table." in second


# Parents -----------------------------------------------------------------------------


def test_a_missing_class_is_described_with_the_kind(claude):
    throwaway = {
        "name": "ThrowawayCup",
        "summary": "A light cup used once.",
        "serves": ["drinking"],
        "defaults": [
            {"slot": "weight", "value": 0.01, "confidence": 0.8, "because": "it is made of paper", "others": []}
        ],
        "parts": [],
        "traits": [],
    }
    knowledge, requests = claude(answer(between=throwaway | {"name": "Cup"}), answer(between=throwaway))
    lineage = [k.__name__ for k in knowledge.kind_or_new("PaperCup", Item).lineage()]
    assert lineage[:3] == ["PaperCup", "ThrowawayCup", "Cup"]
    assert knowledge.origin(knowledge.kind("ThrowawayCup")) is Origin.MODEL
    assert knowledge.slots(knowledge.kind("PaperCup"))["weight"].typical == 0.01
    assert "Cup exists already" in requests[1]["messages"][0]["content"]


def test_a_general_action_is_described_with_the_special_one(claude):
    chain = ExampleDescriber().describe_action(KnowledgeBase(describer=Lookalike()), "Pouring", None, None)
    data = [{key: value for key, value in pack(d).items() if key not in ("origin", "formerly")} for d in chain]
    knowledge, requests = claude({"actions": data[1:]}, {"actions": data}, {"actions": []}, {"actions": data})
    pouring = knowledge.action_or_new("Pouring")
    assert pouring.__base__ is knowledge.action("Transferring")
    assert "Transferring is not a generated action" in requests[1]["messages"][0]["content"]
    with pytest.raises(DescriberError):
        knowledge.action_or_new("Scooping")
    assert '"name": "Transferring"' in requests[2]["messages"][0]["content"]
    assert "at least one action" in requests[3]["messages"][0]["content"]
