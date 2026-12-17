import json
import math

from floodcheck import evaluate as E
from floodcheck import report as R


def test_summary_and_json_from_synthetic_scores():
    items = [{"id": f"i{k}", "gold": "supported", "area": "cork" if k < 2 else "dublin", "kind": "base"}
             for k in range(4)]
    b = E.bench_eval(items, {"checker": {i["id"]: "supported" for i in items}, "s0": {}})
    d = E.draft_eval([{"condition": "c0", "cited": [], "shown": [], "claims": []}])
    text = R.summary(b, {"qwen3-8b": d})
    assert "| checker | 4 | 0 | 1.000" in text and "consistency check" in text
    assert "| s0 | 4 | 4 |" in text and "citation_precision | n/a" in text
    dumped = json.dumps(R._jsonable(d))  # NaN would make invalid JSON
    assert "NaN" not in dumped and math.isnan(d["c0"]["grounded"][0])


def test_summary_sections_for_drafted_selfcheck_and_ablation():
    items = [{"id": f"c{k}", "gold": "contradicted", "area": "cork", "condition": "c1", "model": "m"}
             for k in range(3)]
    sc = E.bench_eval(items, {"s0": {"c0": "unverifiable"}, "s1": {i["id"]: "contradicted" for i in items}},
                      by=("condition",))
    ab = E.bench_eval(items, {"point": {i["id"]: "contradicted" for i in items}}, by=("condition",))
    text = R.summary(None, {}, sc, ab, retried=2)
    assert "Self-verification on drafted claims" in text and "| s1 | 3 | 0 | 1.000" in text
    assert "Point instead of footprint" in text and "2 generations hit the output cap" in text
    assert "| c1 | 3 | 0.000 | 1.000 |" in text


def test_with_retry_swaps_rows(tmp_path, monkeypatch):
    runs, req = tmp_path / "runs", tmp_path / "req"
    for d in (runs / "x-m", runs / "x-retry-m", req):
        d.mkdir(parents=True)
    (runs / "x-m" / "run_meta.json").write_text('{"model": "m"}')
    (req / "x-retry.jsonl").write_text(json.dumps({"id": "a", "stage": "extract", "messages": []}) + "\n")
    (runs / "x-retry-m" / "results.jsonl").write_text(json.dumps({"id": "a", "text": "new"}) + "\n")
    monkeypatch.setattr(R, "RUNS", runs)
    monkeypatch.setattr(R, "REQ", req)
    rows = R._with_retry([{"id": "a", "text": "old"}, {"id": "b", "text": "keep"}], "x", "x-m")
    assert [(r["text"], r.get("retried", False)) for r in rows] == [("new", True), ("keep", False)]
