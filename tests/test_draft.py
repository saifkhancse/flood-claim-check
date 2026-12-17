import json
import string

import pytest

from floodcheck import draft, geo, plans

HAVE_DATA = (geo.RAW / "flood_layers" / "esds_floodmap_ext_f_c").exists() and \
            (geo.RAW / "plans").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run python -m floodcheck.download first")

EXPECTED = {
    "system": {"council"},
    "draft_c0": {"place", "council"},
    "draft_c1": {"place", "council", "passages"},
    "draft_c2": {"place", "council", "passages", "lookup"},
    "extract": {"place", "draft"},
    "selfcheck": {"council_area", "sentence"},
    "selfcheck_plan": {"council_area", "sentence", "passages"},
}


def test_prompt_fields():
    for name, fields in EXPECTED.items():
        found = {f for _, f, _, _ in string.Formatter().parse(draft.prompt(name)) if f}
        assert found == fields, name


def test_extract_prompt_keeps_json_braces():
    text = draft.prompt("extract").format(place="Mallow", draft="1. text")
    assert '"place"' in text and "{" in text and "{place}" not in text


def test_c0_sees_no_plan_or_map():
    text = draft.prompt("draft_c0").format(place="Mallow", council="Cork County Council")
    assert "[p." not in text and "flood map lookup" not in text.lower()


@needs_data
def test_lookup_text():
    t = draft.lookup_text("cork", "Mallow")
    assert t.count("\n") == 5  # 2 hazards x 3 scenarios
    assert "river flooding, 1% annual chance, present day: inside the mapped flood extent" in t
    assert "could not be matched" in draft.lookup_text("cork", "Atlantis")


@needs_data
def test_passages_cite_real_pages():
    text, pages = draft.passages_text("cork", "Skibbereen")
    assert len(pages) == draft.K_PASSAGES
    valid = {c.page for c in plans.chunks("cork")}
    assert set(pages) <= valid and all(f"[p. {p}]" in text for p in pages)


@needs_data
def test_targets_deterministic_and_clean():
    a = draft.targets("dublin")
    assert a == draft.targets("dublin")
    assert len(a) == len(set(a))
    named = draft.flood_named("cork")
    assert "Ballyguyroe North" not in named  # landfill address, not a flood context
    assert "Skibbereen" in named


@needs_data
def test_request_file_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(draft, "OUT", tmp_path)
    rows = draft.draft_requests("cork")
    path = draft.write(rows, "t")
    back = [json.loads(line) for line in path.open(encoding="utf-8")]
    assert len(back) == 3 * len(draft.targets("cork"))
    assert len({r["id"] for r in back}) == len(back)
    for r in back:
        assert r["messages"][0]["role"] == "system" and r["prompt_hash"]
        user = r["messages"][1]["content"]
        assert not any("{" + f + "}" in user for f in ("place", "council", "passages", "lookup"))
        assert ("[p." in user) == (r["condition"] != "c0")
        assert ("flood map lookup" in user.lower()) == (r["condition"] == "c2")


def test_extract_ids_keep_model_and_seed():
    drafts = [{"id": "draft-cork-c1-mallow", "area": "cork", "place": "Mallow", "condition": "c1",
               "sample": s, "model": "qwen3-8b", "text": "1. Mallow floods."} for s in (11, 22)]
    rows = draft.extract_requests(drafts)
    assert [r["id"] for r in rows] == ["extract-cork-c1-mallow-qwen3-8b-s11",
                                       "extract-cork-c1-mallow-qwen3-8b-s22"]
    assert rows[0]["draft_model"] == "qwen3-8b" and "1. Mallow floods." in rows[0]["messages"][0]["content"]


def test_retry_requests_pick_cut_off_outputs(tmp_path):
    import json
    req, res = tmp_path / "r.jsonl", tmp_path / "o.jsonl"
    req.write_text("".join(json.dumps({"id": i, "stage": "extract"}) + "\n" for i in "abc"))
    res.write_text("".join(json.dumps({"id": i, "finish_reason": f}) + "\n"
                           for i, f in [("a", "stop"), ("b", "length"), ("c", "stop")]))
    assert [r["id"] for r in draft.retry_requests(req, res)] == ["b"]


def test_selfcheck_draft_requests_skip_failed_claims(monkeypatch):
    monkeypatch.setattr(draft, "passages_text", lambda area, place, k=5: ("[p. 1] text", [1]))
    claims = [{"extract_id": "extract-x", "k": 0, "area": "cork", "status": "ok", "sentence": "Mallow floods.",
               "claim": {"place": "Mallow"}},
              {"extract_id": "extract-x", "status": "parse_failed"}]
    rows = draft.selfcheck_draft_requests(claims)
    assert [r["id"] for r in rows] == ["s0-extract-x-k0", "s1-extract-x-k0"]
    assert "[p. 1] text" in rows[1]["messages"][0]["content"]
