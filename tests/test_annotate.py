import math

from floodcheck import annotate as A


def test_parse_answer_keeps_only_valid_rows():
    text = 'Here you go\n[{"card": "card_001", "L1": "Yes", "L2": "unsure", "L3": "supported", "L3_reason": "r"},' \
           ' {"card": "card_002", "L1": "maybe", "L2": "yes", "L3": "supported"}]'
    rows = A.parse_answer(text)
    assert [(r["card"], r["L1"], r["L3"]) for r in rows] == [("card_001", "yes", "supported")]
    assert A.parse_answer("no json here") == []


def test_kappa_perfect_and_chance():
    assert A.kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    assert abs(A.kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9
    assert math.isnan(A.kappa([], []))


def test_sample_mixes_gold_and_repeats_with_unique_cards():
    claims = [{"status": "ok", "evidence": {"place_status": "found"}, "extract_id": f"e{i}", "k": 0,
               "area": "cork", "condition": "c1", "verdict": "supported", "target": "Mallow",
               "claim": {"place": "Mallow"}, "sentence": "s"} for i in range(40)]
    bench = [{"id": f"b{i}", "gold": "contradicted", "area": "cork", "text": "t", "place": "Cobh",
              "relation": "at_risk", "hazard": "any", "scenario": "any", "band": "any"} for i in range(20)]
    e = A.sample(claims, bench, n=20)
    kinds = [x["kind"] for x in e]
    assert kinds.count("drafted") == 20 and kinds.count("gold") == 3 and kinds.count("repeat") == 2
    assert len({x["card"] for x in e}) == len(e)


def test_score_reads_gold_repeat_and_kappa():
    key = [{"card": "card_001", "kind": "drafted", "source": "x"},
           {"card": "card_002", "kind": "repeat", "source": "x"},
           {"card": "card_003", "kind": "gold", "source": "b", "gold": "contradicted"}]
    lab = lambda l3: {"L1": "yes", "L2": "yes", "L3": l3}  # noqa: E731
    res = A.score(key, {"card_001": lab("supported"), "card_002": lab("supported"),
                        "card_003": lab("contradicted")}, {"x": "supported"})
    assert res["gold_accuracy"] == 1.0 and res["self_agreement"] == 1.0
    assert res["checker_vs_annotator"]["n"] == 1
