"""
A small world of nobody's household: an island, a shelf and a ledge, three systems made
up for the tests, and a model whose answers are written down by what they are about.
"""

import re
from dataclasses import dataclass, field

import pytest
from kr_systems.knowledge_core import NOT_KNOWN, Model, NoAnswer, Statement, Usage

from kr_systems.coordinator_oo import (
    Coordinator,
    Expert,
    Fact,
    Grade,
    Measure,
    Named,
    Observation,
    OpenChoice,
    OpenNumber,
    OpenWay,
    Option,
    Said,
    Says,
    Source,
    Topic,
)

KINEMATIC = Source(
    name="simulation without forces",
    shows=frozenset({"place", "posture"}),
    is_simulation=True,
)
PHYSICS = Source(
    name="simulation with forces",
    shows=frozenset({"place", "posture", "force"}),
    is_simulation=True,
)
ROBOT = Source(
    name="the robot",
    shows=frozenset({"place", "posture", "force"}),
    is_simulation=False,
)
SPEED = "lowering_speed"
MEASURES = ("it stands on the goal", "nothing pressed on it too hard")
WAY, NUMBER = "wait_for_the_contact", "how_long_to_wait"


@dataclass(eq=False, kw_only=True)
class Told(Statement):
    """
    What a made-up system knows.
    """

    words: str
    said_by: str | None = None
    evidence: list = field(default_factory=list)


@dataclass(eq=False, kw_only=True)
class Made(Expert):
    """
    A system that says what the test has it say.
    """

    name: str
    is_for: str
    topics: tuple
    says: dict = field(default_factory=dict)
    asked: list = field(default_factory=list)
    wrong: list = field(default_factory=list)

    def answer(self, *, topic, step):
        self.asked.append(topic)
        found = self.says.get(topic, [])
        if isinstance(found, Exception):
            raise found
        return [
            Said(
                expert=self,
                words=each["words"],
                original=each.setdefault("original", Told(words=each["words"])),
                what=each.get("what", Named(name=each["words"])),
                **{
                    k: v
                    for k, v in each.items()
                    if k
                    in (
                        "option",
                        "says",
                        "rank",
                        "is_makeshift",
                        "is_whatever_is_taken",
                        "is_unseen",
                    )
                },
            )
            for each in found
        ]

    def look_back(self, *, step, source):
        return [
            each
            for each in step.said
            if each.expert is self and each.words in self.wrong
        ]


@dataclass(kw_only=True)
class Scripted(Model):
    """
    Answers by the contract.

    Statements and facts are named by a part of their words, and the labels are looked
    up in the question.
    """

    name: str = "a scripted model"
    experts: dict = field(
        default_factory=lambda: {"goal": "places", SPEED: "materials"}
    )
    asks: list = field(
        default_factory=lambda: [
            ("goal", "places / usual"),
            (SPEED, "materials / care"),
        ]
    )
    afterwards: list = field(default_factory=lambda: ["it stands on the goal"])
    means: list = field(default_factory=list)
    """
    (part of the words, about, says, cannot be undone, would show)
    """

    dangers_of_the_action: tuple = ()
    """
    Parts of the words of what is dangerous whichever option is taken.
    """

    numbers: dict = field(default_factory=dict)
    """
    By name: (number, parts of what cannot be kept)
    """

    left: tuple = ("none of them", ())
    missing: str = ""
    look_up: tuple = ()
    """
    (question, of), which it wants to know before it chooses.
    """

    asked: list = field(default_factory=list)

    def answer(self, question):
        self.asked.append(question)
        kind = question.subject.partition(" for ")[0]
        answer = {
            "what to ask": self._ask,
            "what it means": self._means,
            "numbers": self._numbers,
        }.get(kind, self._left)(question.text)
        if answer is None:
            raise NoAnswer("nobody is there")
        return answer, Usage()

    def subjects(self):
        return [each.subject.partition(" for ")[0] for each in self.asked]

    def _ask(self, text):
        return {
            "experts": [
                {"field": k, "system": v, "because": "that is what it is for"}
                for k, v in self.experts.items()
            ],
            "questions": [
                {"field": f, "ask": a, "question": "?"} for f, a in self.asks
            ],
            "afterwards": [
                {
                    "what": each,
                    "has_to_be": "so" if each in self.afterwards else "either way",
                    "because": "that is the goal",
                }
                for each in MEASURES
                if each in text
            ],
        }

    @staticmethod
    def _label(text, part):
        return next(
            (
                m[1]
                for m in re.finditer(r"^\s*([swl]\d+): (.*)$", text, re.M)
                if part in m[2]
            ),
            None,
        )

    def _means(self, text):
        found = [(self._label(text, part), *rest) for part, *rest in self.means]
        general = {self._label(text, part) for part in self.dangers_of_the_action}
        return {"readings": [
            {"statement": label, "about": about, "says": says, "cannot_be_undone": "yes" if lasting else "no", "would_show": show or "nothing of that", "because": "it says so",
             "comes_from_this_option": "no" if label in general else "yes"}
            for label, about, says, lasting, show in found if label],
            "nothing_to_mind": [{"about": each, "is_warned_of": "no", "because": "nothing concerns it"} for each in (SPEED, WAY, NUMBER) if f"{each} (a " in text and not any(label and about == each for label, about, *_ in found)]}  # fmt: skip

    def _numbers(self, text):
        out = []
        for name, (number, cannot) in self.numbers.items():
            section = text.partition(f"{name} (a number")[2].partition("(a number")[0]
            labels = re.findall(r"^\s+(s\d+): (.*)$", section, re.M)
            out.append(
                {
                    "name": name,
                    "number": number,
                    "because": "slow enough",
                    "keeps": [
                        each for each, w in labels if not any(c in w for c in cannot)
                    ],
                    "cannot_keep": [
                        each for each, w in labels if any(c in w for c in cannot)
                    ],
                }
            )
        return {"numbers": out}

    def _left(self, text):
        choice, parts = self.left
        offered = [each for each in self.look_up if f"{each[0]} (can be asked of" in text]
        if offered:
            return {
                "choice": "none of them",
                "because": "that has to be known first",
                "rests_on": [],
                "missing": "",
                "look_up": [{"question": q, "of": of} for q, of in offered],
            }
        return {
            "choice": choice,
            "because": "that follows",
            "rests_on": [self._label(text, each) or each for each in parts],
            "missing": self.missing,
        } | ({"look_up": []} if "(can be asked of" in text else {})


class Kitchen:
    """
    The world of the tests, and everything that is needed for a step in it.
    """

    def __init__(self, memory=None, **more):
        self.memory, self.room = memory, {"shelf": True, "ledge": True}
        self.grade = Grade.MEASURED
        self.needs = {}
        self.stands, self.found = True, NOT_KNOWN
        self.ways = []
        self.careful_most = None
        self.world_questions = ()
        self.places = Made(
            name="places",
            is_for="where things usually are",
            topics=(Topic(name="usual", words="where it usually is"),),
        )
        self.materials = Made(
            name="materials",
            is_for="what things are like",
            topics=(Topic(name="care", words="what to mind", warns=True),),
        )
        self.causes = Made(
            name="causes",
            is_for="what makes something go wrong",
            topics=(Topic(name="risks", words="what can go wrong", warns=True),),
        )
        self.places.says["usual"] = [
            {
                "words": "the jar is usually on the shelf",
                "option": "shelf",
                "says": Says.FOR,
                "rank": 0,
            },
            {
                "words": "or else on the ledge",
                "option": "ledge",
                "says": Says.FOR,
                "rank": 1,
            },
        ]
        self.model = Scripted()
        self.coordinator = Coordinator(
            experts=[self.places, self.materials, self.causes], memory=memory, **more
        )

    def facts(self, name):
        def look():
            has = self.room[name]
            return [
                Fact(
                    words=f"there is {'' if has else 'no '}room on the {name}",
                    holds=has,
                    grade=self.grade,
                    option=name,
                    needs=self.needs.get(name, ""),
                    what=Named(name="room"),
                )
            ]

        return look

    def step(self, **more):
        options = [Option(name=each, look=self.facts(each)) for each in self.room]
        return self.coordinator.step(
            name="PutAction", words="put the jar away", things={"moves": "jar"} | more,
            fields=[OpenChoice(name="goal", words="where it goes", options=options),
                    OpenNumber(name=SPEED, words="how fast it is lowered", low=0.01, high=0.4, usual=0.4, unit="m/s", shown_by="force", careful_most=self.careful_most), *self.ways],
            world_questions=self.world_questions,
            measures=[Measure(name="it stands on the goal", kind="place", look=lambda step: Observation(holds=self.stands, words="it stands there" if self.stands else "it does not stand there")),
                      Measure(name="nothing pressed on it too hard", kind="force", look=lambda step: Observation(holds=self.found, words="pressure"))],
        )  # fmt: skip

    def can_wait(self):
        """
        There is a way of doing it that can be added, with a number of its own.
        """
        wait = OpenNumber(
            name=NUMBER,
            words="for how long",
            low=0.1,
            high=5.0,
            usual=1.0,
            unit="s",
            shown_by="place",
        )
        self.ways = [
            OpenWay(
                name=WAY, words="the hand opens only once it stands", numbers=[wait]
            )
        ]
        self.model.experts[WAY] = "causes"
        self.model.asks.append((WAY, "causes / risks"))

    def prepared(self, **more):
        step = self.step(**more)
        with self.coordinator.asking(self.model, most=30):
            step.prepare()
        return step


@pytest.fixture
def kitchen():
    return Kitchen()


@pytest.fixture
def make_kitchen(tmp_path):
    return lambda **more: Kitchen(memory=tmp_path / "coordinator.json", **more)
