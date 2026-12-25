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


def _r3(lines, text="1. Plan for Ballina.", target="Ballina", cfg=None):
    return rw.score(text + "\nCLAIMS\n" + "\n".join(lines), CHK, target, cfg or rw.R3)


def _line(place="Ballina", hazard="river", rel="at risk", head="place: ", scen="present"):
    return f"{head}{place} | hazard: {hazard} | scenario: {scen} | relation: {rel}"


def test_line_start_does_not_matter():
    a, b, c = (_r3([_line(head=h)])["reward"] for h in ("place: ", "Ballina: ", ""))
    assert a == b == c


def test_r3_unreadable_is_the_worst():
    worst = _r3(["Ballina is at risk"])["reward"]
    assert worst == rw.score("no claims at all", CHK, "Ballina", rw.R3)["reward"] == rw.R3["no_block"]
    awful = _r3([_line("Nowhereville", "pluvial")] * 12 + ["junk"] * 20)["reward"]
    assert worst < rw.R3["floor"] <= awful


def test_r3_uncheckable_only_loses_to_a_wrong_guess():
    dodge = _r3([_line(hazard="pluvial"), _line(hazard="groundwater")])
    wrong = _r3([_line(rel="not at risk", scen="any")])
    assert dodge["n_checked"] == 0 and dodge["reward"] < -1.5
    assert _r3([_line(scen="any")])["reward"] > wrong["reward"]


def test_r3_hiding_a_claim_costs():
    good = _line(scen="any")
    assert _r3([good])["reward"] > _r3([good, "Ballina floods"])["reward"]
    assert _r3([good])["reward"] > _r3([good, _line(hazard="pluvial")])["reward"]


def test_r3_blind_answers_earn_nothing():
    for rel in ("at_risk", "not_at_risk"):
        pay = [rw.claim_score(rw.R3, CHK, {"place": k, "relation": rel, "hazard": "river", "scenario": "any"},
                              *CHK.check(k, rel, "river", "any")) for k in ("Ballina", "Crossmolina", "Foxford")]
        assert sum(pay) < 1e-9


def test_r3_off_the_maps_pays_nothing():
    toy = {"places": {k: {"status": "found", "name": k, "fcode": "PPL", "covered": cov, "exposed": exp}
                      for k, cov, exp in (("aaaa", True, ["f_c_0100"]), ("bbbb", True, []), ("cccc", False, ["f_c_0100"]))}}
    c = rw.TableChecker(toy, frozenset())
    assert c.base_rate("river", "current") == 2 / 3 and c.base_rate("river", "current", True) == 1 / 2
    claim = {"place": "cccc", "relation": "at_risk", "hazard": "river", "scenario": "current"}
    assert rw.claim_score(rw.R3, c, claim, *c.check("cccc", "at_risk", "river", "current")) == 0.0


def test_tripwire():
    ok, dodge, bad = {"n_claims": 2, "n_checked": 1}, {"n_claims": 2, "n_checked": 0}, {"n_claims": 0, "n_checked": 0}
    assert rw.tripwire([]) is None
    assert rw.tripwire([ok] * 21 + [dodge] * 69 + [bad] * 10) is None      # the untrained model
    assert "unreadable" in rw.tripwire([bad] * 60 + [ok] * 40)
    assert "nothing checkable" in rw.tripwire([dodge] * 95 + [ok] * 5)


def test_missing_scenario_layer_is_uncheckable():
    toy = {"places": {**TOY["places"], "duleek": {
        "status": "found", "name": "Duleek", "fcode": "PPL", "covered": True,
        "exposed": ["f_c_0100"], "unknown": ["f_h_0010", "f_h_0100", "f_h_1000"]}}}
    c = rw.TableChecker(toy, frozenset())
    for rel in ("at_risk", "not_at_risk"):
        assert c.check("Duleek", rel, "river", "hefs") == ("unverifiable", "scenario_not_mapped")
    assert c.check("Duleek", "at_risk", "river", "current")[0] == "supported"
    assert c.check("Duleek", "at_risk", "river", "any")[0] == "supported"
    # a town with no high-end layer says nothing about how common high-end flooding is
    assert c.base_rate("river", "hefs", True) == CHK.base_rate("river", "hefs", True)
    s = rw.score("1. Plan for Duleek.\n\nCLAIMS\nplace: Duleek | hazard: river | "
                 "scenario: high-end future | relation: at risk\n", c, "Duleek", rw.R3)
    assert s["n_checked"] == 0 and s["uncheckable"] == 1.0
