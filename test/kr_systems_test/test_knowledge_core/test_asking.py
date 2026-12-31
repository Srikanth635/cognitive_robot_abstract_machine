"""How a model is asked, and what becomes of its answers.  Nothing here reaches the network."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from kr_systems.knowledge_core import (
    NUMBER,
    Asking,
    Claude,
    Contract,
    DamagedFile,
    Journal,
    Learned,
    Model,
    NoAnswer,
    NobodyThere,
    Prepared,
    Question,
    Recorded,
    Unreadable,
    Usage,
    one_of,
    record,
    settle,
    violations,
)  # fmt: skip


class Doubling(Contract):
    task, rules = "Double a number.", ("Be exact.", "Be quick.")

    def subject(self, about):
        return f"twice {about}"

    def background(self, about):
        return {"number": str(about), "nothing": ""}

    def request(self, about):
        return "Double it."

    def schema(self, about):
        return record(double=NUMBER)

    def read(self, about, data):
        return data["double"]

    def check(self, about, answer):
        return [] if answer == 2 * about else [f"{answer} is not twice {about}."]


class Lenient(Doubling):
    keeps_what_is_right = True


def asking(answers, most=10):
    return Asking(model=Prepared(answers={"twice 2": answers}), most=most)


def test_every_question_is_built_the_same_way():
    question = Doubling().question(2)
    assert question.system == "Double a number.\n\n<rules>\n1. Be exact.\n2. Be quick.\n</rules>"
    assert question.text == "<number>\n2\n</number>\n\nDouble it.", "an empty section is left out"
    assert question.subject == "twice 2" and question.form == record(double=NUMBER)


def test_what_is_wrong_is_sent_back_once():
    asked = asking([{"double": 5}, {"double": 4}])
    assert asked.put(Doubling(), 2) == {"double": 4} and not asked.problems
    assert "5 is not twice 2." in asked.model.asked[1].text and '{"double": 5}' in asked.model.asked[1].text
    assert [call.problems for call in asked.calls] == [("5 is not twice 2.",), ()]


@pytest.mark.parametrize("answer", [{}, {"double": "four"}, {"double": 4, "more": 1}, [4], None])
def test_an_answer_in_another_form_is_never_used(answer):
    asked = Asking(model=Prepared(answers={"twice 2": [answer]}))
    assert asked.put(Lenient(), 2) is None and len(asked.calls) == 2
    assert asked.put(Lenient(), 2) is None and len(asked.calls) == 2, "the same is not asked again"


def test_what_stays_wrong_is_only_used_if_the_contract_says_so():
    strict, lenient = asking({"double": 5}), asking({"double": 5})
    assert strict.put(Doubling(), 2) is None and lenient.put(Lenient(), 2) == {"double": 5}
    assert strict.problems == lenient.problems == {"twice 2": "5 is not twice 2."}


def test_no_more_questions_than_allowed():
    asked = asking([{"double": 5}, {"double": 4}], most=1)
    assert asked.put(Doubling(), 2) is None and asked.problems["twice 2"] == "5 is not twice 2."
    assert asked.put(Doubling(), 3) is None and "No more than 1" in asked.problems["twice 3"]


def test_if_nobody_is_there_nobody_is_asked_again():
    class Nobody(Model):
        asked = 0

        def answer(self, question):
            self.asked += 1
            raise NobodyThere("gone")

    asked = Asking(model=Nobody())
    assert asked.put(Doubling(), 2) is asked.put(Doubling(), 3) is None
    assert asked.model.asked == 1 and asked.problems == {"twice 2": "gone", "twice 3": "gone"}


def test_a_contract_says_how_often_it_is_put():
    model = Prepared(answers={"twice 2": {"double": 5}})
    assert len(settle(model, Doubling(), 2, attempts=4).problems) == 1 and len(model.asked) == 4


def test_forms():
    form = record(word=one_of(("yes", "no")), optional={"sure": NUMBER})
    assert violations(form, {"word": "yes"}) == [] == violations(form, {"word": "no", "sure": 1})
    assert violations(form, {"word": "maybe"}) == ["word must be one of yes, no, not 'maybe'."]
    assert violations(form, {"word": "yes", "sure": True}) == ["sure must be a number."]


# What is kept -----------------------------------------------------------------------------------------


def test_what_was_learned_is_kept_and_shared(tmp_path):
    path = tmp_path / "new" / "learned.json"
    one, other = (Learned(path, sorts=("things", "actions")) for _ in range(2))
    one.note("things", "Vase", {"found": "thing"}, "a model")
    other.note("actions", "wave", {"found": "action"}, "a model")
    again = Learned(path, sorts=("things", "actions"), needs=("found",))
    assert again["things"]["Vase"]["model"] == "a model" and set(again["actions"]) == {"wave"}
    assert again.forget("things", "Vase") and not again.forget("things", "Vase")
    assert not Learned(path, sorts=("things", "actions"))["things"]
    assert [each.name for each in path.parent.iterdir()] == ["learned.json"], "no half-written file is left"


@pytest.mark.parametrize("text", ["{", "[]", '{"things": {"Vase": {}}}', '{"things": {"Vase": {"model": "m", "answer": {}}}}'])
def test_a_damaged_file_is_reported(tmp_path, text):
    (tmp_path / "file").write_text(text)
    with pytest.raises(DamagedFile, match="damaged"):
        Learned(tmp_path / "file", sorts=("things",), needs=("found",))


def test_a_run_can_be_repeated_without_a_model(tmp_path):
    question, model = Doubling().question(2), Prepared(answers={"twice 2": {"double": 4}})
    assert Recorded(path=tmp_path / "file", model=model).answer(question)[0] == {"double": 4}
    assert Recorded(path=tmp_path / "file").answer(question) == ({"double": 4}, None)
    with pytest.raises(NoAnswer):
        Recorded(path=tmp_path / "file").answer(Doubling().question(3))


def test_a_journal_has_a_line_for_every_call(tmp_path):
    model = Prepared(answers={"twice 2": [{"double": 5}, {"double": 4}]})
    Asking(model=Journal(path=tmp_path / "calls", model=model)).put(Doubling(), 2)
    first, second = map(json.loads, (tmp_path / "calls").read_text().splitlines())
    assert first["problems"] and not second["problems"] and second["attempt"] == 2 and second["answer"] == {"double": 4}


# Claude ------------------------------------------------------------------------------------------------

QUESTION = Question(subject="x", system="s", text="t", form=record(double=NUMBER))
REQUEST = httpx2.Request("POST", "https://nowhere")


class Client:
    def __init__(self, *replies):
        self.replies, self.asked = [*replies], []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.asked.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text, reason = reply
        usage = SimpleNamespace(input_tokens=5, output_tokens=7)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=reason, usage=usage)


def refused(status, message="no"):
    return anthropic.APIStatusError(message, response=httpx2.Response(status, request=REQUEST), body=None)


def test_what_is_sent_to_claude():
    client = Client(('{"double": 4}', "end_turn"), ('{"double": 4}', "end_turn"))
    assert Claude(client=client).answer(QUESTION) == ({"double": 4}, Usage(read=5, written=7))
    Claude(client=client, model="claude-sonnet-5-6").answer(QUESTION)
    haiku, sonnet = client.asked
    assert haiku["output_config"]["format"]["schema"] == QUESTION.form and "fallbacks" not in haiku and sonnet["fallbacks"] == "default"


def test_a_form_that_is_too_large_is_written_into_the_question():
    fenced = '```json\n{"double": 4}\n```'
    client = Client(refused(400, "The compiled grammar is too large."), (fenced, "end_turn"), (fenced, "end_turn"))
    claude = Claude(client=client)
    assert claude.answer(QUESTION)[0] == claude.answer(QUESTION)[0] == {"double": 4}
    assert ["format" in each["output_config"] for each in client.asked] == [True, False, False], "it is only tried once"


@pytest.mark.parametrize(
    ("reply", "error"),
    [(("{", "end_turn"), Unreadable), (("", "refusal"), NoAnswer), (("{}", "max_tokens"), NoAnswer), (refused(400), NoAnswer),
     (refused(401), NobodyThere), (refused(529), NobodyThere), (anthropic.APIConnectionError(request=REQUEST), NobodyThere)],
)  # fmt: skip
def test_when_claude_does_not_answer(reply, error):
    with pytest.raises(NoAnswer) as raised:
        Claude(client=Client(reply)).answer(QUESTION)
    assert type(raised.value) is error
