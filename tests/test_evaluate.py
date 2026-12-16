import math

import pytest

from floodcheck import evaluate as E


def test_bootstrap_constant_and_empty():
    assert E.bootstrap_ci([1.0] * 20, lambda xs: sum(xs) / len(xs)) == (1.0, 1.0, 1.0)
    point, lo, hi = E.bootstrap_ci([], lambda xs: math.nan)
    assert math.isnan(lo) and math.isnan(hi)


def test_bootstrap_interval_contains_point():
    xs = [i % 2 for i in range(200)]
    point, lo, hi = E.bootstrap_ci(xs, lambda v: sum(v) / len(v))
    assert lo <= point <= hi and 0.38 < lo < 0.5 < hi < 0.62


def test_mcnemar_exact():
    a = [True] * 10
    b = [True] * 5 + [False] * 5
    r = E.mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (5, 0)
    assert r["p"] == pytest.approx(2 / 32)
    assert E.mcnemar_exact(a, a)["p"] == 1.0


def test_label_scores_and_abstentions():
    gold = ["supported", "contradicted", "unverifiable", "supported"]
    s = E.label_scores(gold, gold)
    assert s["accuracy"][0] == 1.0 and s["macro_f1"][0] == 1.0
    s = E.label_scores(gold, ["supported", None, "unverifiable", "contradicted"])
    assert s["abstain"] == 1 and s["accuracy"][0] == 0.5
    assert s["per_label"]["contradicted"]["precision"] == 0.0
    assert s["confusion"]["contradicted->none"] == 1


def test_bench_eval_groups_and_pairs():
    items = [{"id": f"i{k}", "gold": "supported" if k % 2 else "contradicted",
              "area": "cork" if k < 4 else "dublin", "kind": "base"} for k in range(8)]
    checker = {it["id"]: it["gold"] for it in items}
    model = {it["id"]: "supported" for it in items[:6]}  # last two never answered
    r = E.bench_eval(items, {"checker": checker, "s0": model})
    assert r["overall"]["checker"]["accuracy"][0] == 1.0
    assert r["overall"]["s0"]["abstain"] == 2
    assert r["groups"]["area"]["cork"]["s0"]["accuracy"] == 0.5
    assert E.transfer_gap(r, "s0") == pytest.approx(0.5 - 0.25)
    assert r["paired"]["checker vs s0"]["only_a"] == 5


def test_citation_precision():
    assert E.citation_precision([3, 4, 9], [3, 4, 5]) == pytest.approx(2 / 3)
    assert math.isnan(E.citation_precision([], [1]))


def _claim(verdict, grounded=True, features=()):
    return {"status": "ok", "verdict": verdict, "reason": "r", "grounded": grounded,
            "features": [{"label": f} for f in features]}


def test_draft_eval():
    drafts = [
        {"condition": "c0", "cited": [], "shown": [],
         "claims": [_claim("supported", features=["far"]), _claim("unverifiable", grounded=False)]},
        {"condition": "c0", "cited": [], "shown": [], "claims": [{"status": "parse_failed"}]},
        {"condition": "c1", "cited": [2, 7], "shown": [2, 3],
         "claims": [_claim("supported", features=["near"]), _claim("contradicted")]},
    ]
    r = E.draft_eval(drafts)
    c0, c1 = r["c0"], r["c1"]
    assert c0["drafts"] == 2 and c0["parse_failed"] == 1
    assert c0["claims_per_draft"][0] == 1.0
    assert c0["grounded"][0] == 0.5 and c0["supported"][0] == 0.5
    assert c0["feature_far"][0] == 1.0 and c0["supported_but_wrong_feature"] == 1
    assert c1["citation_precision"][0] == 0.5 and c1["supported_but_wrong_feature"] == 0
