import random

import pytest

from floodcheck import reward as rw

TOY = {"places": {
    "ballina": {"status": "found", "name": "Ballina", "fcode": "PPL", "covered": True,
                "exposed": ["f_c_0100", "f_m_0100", "f_h_0100", "f_h_1000"]},
    "crossmolina": {"status": "found", "name": "Crossmolina", "fcode": "PPL", "covered": True,
                    "exposed": []},
    "belmullet": {"status": "found", "name": "Belmullet", "fcode": "PPL", "covered": False,
                  "exposed": []},
    "foxford": {"status": "found", "name": "Foxford", "fcode": "PPL", "covered": True,
                "exposed": ["f_h_1000"]},
    "newport": {"status": "ambiguous"},
}}
CHK = rw.TableChecker(TOY, frozenset({"cork", "ballina"}))


def test_table_logic():
    assert CHK.check("Ballina", hazard="river", scenario="current") == ("supported", "footprint")
    assert CHK.check("Ballina", hazard="coastal") == ("contradicted", "mapped")
    assert CHK.check("Ballina", "not_at_risk", "river")[0] == "contradicted"
    assert CHK.check("Crossmolina", "not_at_risk")[0] == "supported"
    assert CHK.check("Belmullet") == ("unverifiable", "no_coverage")
    assert CHK.check("Foxford", scenario="current") == ("contradicted", "mapped")
    assert CHK.check("Foxford", scenario="hefs") == ("supported", "footprint")  # future only
    assert CHK.check("Foxford", scenario="hefs", band="medium")[0] == "contradicted"
    assert CHK.check("Newport") == ("unverifiable", "place_ambiguous")
    assert CHK.check("Cork") == ("unverifiable", "place_outside_area")
    assert CHK.check("Cooled") == ("unverifiable", "place_not_found")
    assert CHK.check("Ballina, Co. Mayo", hazard="pluvial") == ("unverifiable", "hazard_not_mapped")


DRAFT = """1. Raise the quay wall in Ballina along the River Moy to cut present-day river flooding.
2. Plan for future river flooding upstream at Foxford.
3. Add sustainable drainage in Crossmolina for heavy rain.

CLAIMS
place: Ballina | hazard: river | scenario: present | relation: at risk
place: Foxford | hazard: river | scenario: high-end future | relation: at risk
place: Crossmolina | hazard: pluvial | scenario: any | relation: at risk
"""


def test_score_good_draft():
    s = rw.score(DRAFT, CHK, "Ballina")
    assert [v["label"] for v in s["verdicts"]] == ["supported", "supported", "unverifiable"]
    assert s["faith"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["info"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["spec"] == 1.0 and s["undeclared"] == 0.0 and s["orphan"] == 0.0
    assert s["target_declared"]


def test_score_penalties():
    assert rw.score("1. Something vague.", CHK, "Ballina")["reward"] == rw.R1["no_block"]
    bad = DRAFT.replace("place: Foxford | hazard: river | scenario: high-end future",
                        "place: Foxford | hazard: river | scenario: present")
    assert rw.score(bad, CHK, "Ballina")["reward"] < rw.score(DRAFT, CHK, "Ballina")["reward"]
    # a place named in the text but left out of the block costs reward
    hidden = DRAFT.replace("place: Foxford | hazard: river | scenario: high-end future | relation: at risk\n", "")
    assert rw.score(hidden, CHK, "Ballina")["undeclared"] > 0
    # a declared place the text never names is an orphan
    orphan = DRAFT + "place: Belmullet | hazard: coastal | scenario: any | relation: at risk\n"
    assert rw.score(orphan, CHK, "Ballina")["orphan"] > 0
    # saying nothing checkable earns less than saying true things
    vague = "1. Add drainage in Ballina.\n\nCLAIMS\nplace: Ballina | hazard: pluvial | scenario: any | relation: at risk\n"
    assert rw.score(vague, CHK, "Ballina")["reward"] < rw.score(DRAFT, CHK, "Ballina")["reward"]


def test_parse_variants():
    claims, bad = rw.parse_claims(["- Place: Ballina | Hazard: Coastal | Scenario: Mid-range future | Relation: Not at risk",
                                   "place: X | hazard: wind | scenario: any | relation: at risk", "junk"])
    assert claims == [{"place": "Ballina", "hazard": "coastal", "scenario": "mrfs", "relation": "not_at_risk"}]
    assert bad == 2


def test_norm_matches_geo():
    from floodcheck import geo
    for s in ["St. Mary's Quay", "Cobh, Co. Cork", "Baile Átha Cliath", "Ringsend (Dublin 4)",
              "The Village of Blarney", "Clonakilty Town"]:
        assert rw.norm(s) == geo.norm(s)
        assert rw.strip_qualifiers(s) == geo.strip_qualifiers(s)


@pytest.mark.parametrize("area", ["cork", "dublin"])
def test_table_matches_geometric_checker(area):
    if not (rw.TABLE_DIR / f"{area}.json.gz").exists():
        pytest.skip("table not built")
    from floodcheck.checker import Claim, check
    tabs, nat = rw.load_tables([area])
    chk = rw.TableChecker(tabs[area], nat)
    rng = random.Random(7)
    keys = rng.sample(sorted(tabs[area]["places"]), 60) + ["cooled", "galway", "cork harbour"]
    combos = [("at_risk", "any", "any", "any"), ("at_risk", "river", "current", "medium"),
              ("not_at_risk", "coastal", "hefs", "any"), ("at_risk", "any", "mrfs", "low"),
              ("at_risk", "pluvial", "any", "any")]
    for k in keys:
        for rel, hz, sc, bd in combos:
            v = check(Claim(k, rel, hz, sc, bd), area)
            label, reason = chk.check(k, rel, hz, sc, bd)
            assert label == v.label, (k, rel, hz, sc, bd)
            if label == "unverifiable":
                assert reason == v.reason


def _block(lines):
    return "1. Plan for Ballina and Crossmolina.\nCLAIMS\n" + "\n".join(
        f"place: {p} | hazard: river | scenario: any | relation: {r}" for p, r in lines)


def test_r2_base_rate_neutral():
    # toy council: 3 covered populated places, 2 exposed (river, any) -> b = 2/3
    assert abs(CHK.base_rate("river", "any") - 2 / 3) < 1e-9
    keys = ["Ballina", "Crossmolina", "Foxford"]
    blind = [rw.claim_score(rw.R2, CHK, {"relation": "at_risk", "hazard": "river", "scenario": "any"},
                            *CHK.check(k, "at_risk", "river", "any")) for k in keys]
    assert abs(sum(blind)) < 1e-9                       # saying "at risk" everywhere earns nothing
    clear = [rw.claim_score(rw.R2, CHK, {"relation": "not_at_risk", "hazard": "river", "scenario": "any"},
                            *CHK.check(k, "not_at_risk", "river", "any")) for k in keys]
    assert sum(clear) < 0                               # blanket all-clear loses


def test_r2_rewards_knowledge_and_places_add_up():
    right = rw.score(_block([("Ballina", "at risk"), ("Crossmolina", "not at risk")]), CHK, "Ballina", rw.R2)
    one = rw.score(_block([("Ballina", "at risk")]).replace(" and Crossmolina", ""), CHK, "Ballina", rw.R2)
    wrong = rw.score(_block([("Ballina", "not at risk"), ("Crossmolina", "at risk")]), CHK, "Ballina", rw.R2)
    assert right["reward"] > one["reward"] > 0 > wrong["reward"]


def test_graded_threshold():
    toy = {"places": {
        "ballina": {"status": "found", "name": "Ballina", "fcode": "PPL", "covered": True,
                    "exposed": ["f_c_0100"], "frac": {"f_c_0100": 0.30}},
        "crossmolina": {"status": "found", "name": "Crossmolina", "fcode": "PPL", "covered": True,
                        "exposed": ["f_c_0100"], "frac": {"f_c_0100": 0.004}},
        "foxford": {"status": "found", "name": "Foxford", "fcode": "PPL", "covered": True,
                    "exposed": [], "frac": {"f_c_0100": 0.0001}}}}
    touch = rw.TableChecker(toy, frozenset())
    graded = rw.TableChecker(toy, frozenset(), min_frac=0.05)
    assert touch.check("Crossmolina", "at_risk", "river", "current")[0] == "supported"
    assert graded.check("Crossmolina", "at_risk", "river", "current")[0] == "contradicted"
    assert graded.check("Ballina", "at_risk", "river", "current")[0] == "supported"
    assert graded.check("Foxford", "not_at_risk", "river", "current")[0] == "supported"
    assert abs(touch.base_rate("river", "current") - 2 / 3) < 1e-9
    assert abs(graded.base_rate("river", "current") - 1 / 3) < 1e-9
