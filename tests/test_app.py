import json

import pytest

from floodcheck import app, geo
from floodcheck.checker import Claim

HAVE_DATA = (geo.RAW / "flood_layers" / "esds_floodmap_ext_f_c").exists() and \
            (geo.RAW / "boundaries" / "local_authorities_2024.geojson").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="run python -m floodcheck.download first")


@needs_data
def test_check_page_draws_the_verdict_and_layers(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUT", tmp_path)
    path = app.check_page(Claim("Bandon", "at_risk", "river", "current", "medium"), "cork",
                          "The Bandon River floods the town centre.")
    page = path.read_text(encoding="utf-8")
    assert path.parent == tmp_path
    assert "supported" in page and "river current medium" in page and "Bandon footprint" in page


@needs_data
def test_check_page_for_an_unknown_place_still_writes_a_page(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUT", tmp_path)
    page = app.check_page(Claim("Nowhereville Xq", "at_risk", "any", "any", "any"), "cork").read_text(encoding="utf-8")
    assert "unverifiable" in page


@needs_data
def test_explore_page_marks_places(tmp_path, monkeypatch):
    from floodcheck import report
    monkeypatch.setattr(app, "OUT", tmp_path)
    monkeypatch.setattr(report, "EVAL", tmp_path)
    (tmp_path / "t").mkdir()
    rows = [{"status": "ok", "area": "cork", "target": "Bandon", "verdict": v, "condition": "c1",
             "draft_model": "m", "sentence": "s <b>"} for v in ("supported", "contradicted")]
    (tmp_path / "t" / "claims.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    page = app.explore_page("t").read_text(encoding="utf-8")
    assert "Bandon: 50% contradicted" in page and "s &lt;b&gt;" in page
