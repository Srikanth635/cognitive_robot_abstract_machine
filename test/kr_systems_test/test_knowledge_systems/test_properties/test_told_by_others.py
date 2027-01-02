"""What other systems know of a kind of thing, before a model is asked."""

from kr_systems import BasicFact, BasicFacts, Claim, Extent, Rank, TellsBasicFacts
from kr_systems.knowledge_systems.frames.digital_twin import Frames as AllFrames
from kr_systems.knowledge_systems.properties import Properties
from .test_learning import WHISK, prepared


class Frames(TellsBasicFacts):
    def basic_facts(self):
        heavy = Extent(low=0.012, high=0.025)
        return [Claim(kind="whisk", fact=BasicFact.MASS, value=heavy, rank=Rank.WRITTEN, told_by="frames")]


def test_what_is_known_is_not_asked_and_counts_more_than_a_guess(tmp_path):
    light = {**WHISK, "quantities": [each for each in WHISK["quantities"] if each["name"] != "weight"]}
    path = tmp_path / "learned.json"
    for said in (light, WHISK):
        path.unlink(missing_ok=True)
        properties, model = Properties(learned=path), prepared(**{"thing Whisk": said})
        BasicFacts(systems=[properties, Frames()]).connect()
        with properties.asking(model):
            weight = properties.of("Whisk").details("weight")
        assert weight.said_by is None and (weight.value.low, weight.value.high) == (0.012, 0.025)
        assert "for anything that is no Vessel" not in model.asked[0].text and "known_already" in model.asked[0].text
    again = Properties(learned=path)
    assert again.of("Whisk").details("weight").value.high == 0.02
    BasicFacts(systems=[again, Frames()]).connect()
    assert again.of("Whisk").details("weight").value.high == 0.025
    assert {each.value.high for each in again.basic_facts() if each.kind == "Whisk" and each.fact is BasicFact.MASS} == {0.02}


def test_a_can_of_which_a_model_only_gives_the_empty_weight_weighs_what_cans_do():
    empty = {"name": "empty_weight", "low": 0.015, "typical": 0.025, "high": 0.04, "sure": 0.8}
    can = {**WHISK, "sort": "Vessel", "quantities": [empty]}
    properties, model = Properties(), prepared(**{"thing TomatoSoup": can})
    BasicFacts(systems=[properties, AllFrames()]).connect()
    with properties.asking(model):
        soup = properties.of("TomatoSoup")
    told = properties.told_by_others("Can")[BasicFact.MASS].value
    assert (soup.weight.low, soup.weight.high) == (told.low, told.high)
    assert float(soup.empty_weight) == empty["typical"]
