from floodcheck import labels

C = {"place": "Durrus", "relation": "at_risk", "hazard": "coastal", "scenario": "any", "band": "any"}


def test_sample_fills_every_cell_and_keeps_sizes():
    rows = [{"area": "cork", "claim": C | {"place": f"p{i}"}, "new_verdict": v, "dropped": d}
            for v in ("supported", "contradicted") for d in ([], ["band"]) for i in range(9)]
    got = labels.sample(rows, 8)
    assert len(got) == 8 and {tuple(g["cell"]) for g in got} == {(v, d) for v in ("supported", "contradicted") for d in (True, False)}
    assert all(g["cell_size"] == 9 for g in got) and len({g["claim"]["place"] for g in got}) == 8


def test_score_against_a_person():
    old = C | {"scenario": "hefs"}
    key = [{"card": f"c{i}", "source": f"s{i % 2}", "claim": C, "reader": old, "new_verdict": "supported",
            "cell": ["supported", True], "cell_size": 5} | ({"repeat": True} if i == 2 else {}) for i in range(3)]
    lab = {"relation": "at_risk", "hazard": ["coastal"], "scenario": ["any"], "band": ["any"], "map": "supported"}
    got = labels.score(key, {"c0": lab, "c1": lab | {"map": "contradicted"}, "c2": lab})
    assert got["reader as it was"]["plain"] == 0 and got["reader, stated only"]["plain"] == 1
    assert got["checker = person"]["weighted"] == .5 and got["same answer twice"] == [1, 1]
    # a sentence that makes no claim can never be read right
    none = {"relation": "none", "hazard": [], "scenario": [], "band": []}
    assert not labels.faithful(C, none)


def test_plain_words():
    assert labels.plain(C) == "Durrus is at risk of flooding from the sea, time not stated, chance not stated."


def test_a_vaguer_claim_is_not_a_wrong_one():
    lab = {"relation": "at_risk", "hazard": ["river"], "scenario": ["current"], "band": ["any"]}
    claim = {"relation": "at_risk", "hazard": "river", "scenario": "current", "band": "any"}
    assert labels.miss(claim, lab) == "same"
    assert labels.miss(claim | {"scenario": "any"}, lab) == "vaguer"
    assert labels.miss(claim | {"scenario": "any", "hazard": "coastal"}, lab) == "wrong"
    assert labels.miss(claim | {"relation": "not_at_risk"}, lab) == "wrong"
