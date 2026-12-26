import json

import pytest

from floodcheck import parse
from test_checker import needs_data


def test_loads_json_clean_and_repaired():
    assert parse.loads_json('{"a": 1}') == ({"a": 1}, "clean")
    v, how = parse.loads_json('Sure! ```json\n{"label": "supported", "reason": "a } in text"}\n``` done')
    assert v == {"label": "supported", "reason": "a } in text"} and how == "repaired"
    assert parse.loads_json("no json here") == (None, "failed")
    assert parse.loads_json('{"a": ') == (None, "failed")


def test_field_synonyms():
    claim, err = parse.to_claim({"place": "Mallow", "relation": "At Risk", "hazard": "Fluvial",
                                 "scenario": "present day", "band": "1%"})
    assert err is None
    assert (claim.relation, claim.hazard, claim.scenario, claim.band) == \
           ("at_risk", "river", "current", "medium")
    assert parse.to_claim({"place": "Mallow", "relation": "maybe"})[0] is None


def test_selfcheck_labels():
    rows = [{"id": "a", "text": '{"label": "Contradicted", "reason": "x"}'},
            {"id": "b", "text": "I think this is unverifiable."},
            {"id": "c", "text": "supported or contradicted"}]
    got = {r["id"]: (r["label"], r["json"]) for r in parse.selfcheck_labels(rows)}
    assert got == {"a": ("contradicted", "clean"), "b": ("unverifiable", "label_from_text"),
                   "c": (None, "failed")}


def test_cited_pages():
    assert parse.cited_pages("Do X [p. 12]. Also Y [p.3] and [p 40].") == [12, 3, 40]


def test_join(tmp_path):
    req = tmp_path / "r.jsonl"
    res = tmp_path / "o.jsonl"
    req.write_text(json.dumps({"id": "x", "area": "cork", "messages": [], "prompt_hash": "h"}) + "\n")
    res.write_text(json.dumps({"id": "x", "sample": 11, "text": "t"}) + "\n")
    assert parse.join(req, res) == [{"id": "x", "area": "cork", "sample": 11, "text": "t"}]


@needs_data
def test_claims_end_to_end():
    draft = "1. Raise the quay walls in Youghal, which floods from the sea today. 2. Nothing else."
    out = json.dumps({"claims": [
        {"place": "Youghal", "relation": "at_risk", "hazard": "coastal", "scenario": "current",
         "band": "any", "sentence": "Raise the quay walls in Youghal, which floods from the sea today."},
        {"place": "Mallow", "relation": "at_risk", "hazard": "river", "scenario": "any",
         "band": "any", "sentence": "Mallow floods often."},
        {"place": "Mallow", "relation": "sometimes"}]})
    row = {"id": "e1", "area": "cork", "place": "Youghal", "condition": "c0", "text": out}
    got = parse.claims([row], {"e1": draft})
    assert [g["status"] for g in got] == ["ok", "ok", "invalid_claim"]
    assert got[0]["verdict"] == "supported" and got[0]["grounded"]
    assert not got[1]["grounded"]  # sentence not in the draft: extraction invented it
    bad = parse.claims([row | {"text": "sorry"}], {})
    assert bad == [{"extract_id": "e1", "status": "parse_failed", "json": "failed", "retried": False}]


def test_only_stated_drops_what_the_sentence_does_not_say():
    raw = {"place": "Durrus", "relation": "at_risk", "hazard": "coastal", "scenario": "hefs", "band": "any"}
    got, dropped = parse.only_stated(raw, "Durrus is low-lying and open to coastal flooding.")
    assert (got["hazard"], got["scenario"], dropped) == ("coastal", "any", ["scenario"])
    said = raw | {"scenario": "current", "band": "medium"}
    text = "Durrus has coastal flooding at present in a 1 in 200 year event."
    assert parse.only_stated(said, text) == (said, [])
    # 0.1% is not 1%, and "future" alone names no level
    assert parse.only_stated(said, "Coastal flooding at present, 0.1% a year.")[1] == ["band"]
    assert parse.only_stated(raw, "Coastal flooding will grow in the future.")[0]["scenario"] == "any"
    assert raw["scenario"] == "hefs"
