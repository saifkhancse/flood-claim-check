"""The flood map checker as a training reward for a drafting model.

The drafter writes its actions as before and then declares every place claim it made in a
small typed block (the claim language):

    CLAIMS
    place: Ballina | hazard: river | scenario: present | relation: at risk

Each declared claim is checked against the OPW extents. On Kaggle there is no geopandas and
no map data, so the geometry is done here, once: build_table() stores, for every place name
of a council, its geocoding status, whether it lies inside mapped coverage and which of the
18 flood layers it touches. TableChecker then gives exactly the verdict checker.check would
(tests/test_reward.py compares the two), from that table alone.

Licence note: the table is derived from CC BY-NC-ND layers. It is written under outputs/
(git-ignored), travels only inside private Kaggle jobs, and is never committed or shared.

Everything below the "pure python" line must import nothing outside the standard library:
kaggle_rl.py copies that part of this file into the job.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

TABLE_DIR = Path(__file__).resolve().parents[2] / "outputs" / "rl" / "tables"


def build_table(area: str) -> dict:
    """One record per name in the council's name index. Found places keep, per flood layer they
    touch, the share of their footprint under it ("frac"), so the reward can ask how much of a
    place floods and not only whether it touches a flood extent. "exposed" keeps the checker's
    own rule (overlap of at least MIN_OVERLAP_M2) and matches check() exactly."""
    from . import geo
    from .checker import MIN_COVERAGE, MIN_OVERLAP_M2, _coverage, _overlap

    layers = {geo.layer_key(h, s, b): geo.flood_layer(area, h, s, b) for h, s, b in geo.all_layers()}
    places = {}
    for key in geo.name_index(area):
        p = geo.geocode(key, area)
        rec = {"status": p.status}
        if p.status == "found":
            cov, _ = _coverage(p.footprint, area)
            exposed, frac = [], {}
            for lk, layer in layers.items():
                m2, f, hit = _overlap(p.footprint, layer)
                if hit:
                    exposed.append(lk)
                if m2 > 0 or hit:
                    frac[lk] = 1.0 if p.footprint.geom_type == "Point" else round(f, 4)
            rec.update(name=p.name, fcode=p.fcode, covered=cov >= MIN_COVERAGE,
                       exposed=sorted(exposed), frac=frac,
                       fp_m2=round(float(p.footprint.area), 1))
        places[key] = rec
    return {"area": area, "places": places, "graded": True, "min_overlap_m2": MIN_OVERLAP_M2}


def national_table() -> list[str]:
    from . import geo
    return sorted(geo.national_names())


def write_tables(areas: list[str], force: bool = False) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for a in areas:
        path = TABLE_DIR / f"{a}.json.gz"
        if force or not path.exists():
            t = build_table(a)
            path.write_bytes(gzip.compress(json.dumps(t).encode("utf-8")))
            print(a, len(t["places"]), "names", flush=True)
    nat = TABLE_DIR / "national_names.json.gz"
    if not nat.exists():
        nat.write_bytes(gzip.compress(json.dumps(national_table()).encode("utf-8")))


def load_tables(areas: list[str]) -> tuple[dict, frozenset]:
    tabs = {a: json.loads(gzip.decompress((TABLE_DIR / f"{a}.json.gz").read_bytes())) for a in areas}
    nat = json.loads(gzip.decompress((TABLE_DIR / "national_names.json.gz").read_bytes()))
    return tabs, frozenset(nat)


# ======================================================================== pure python
import re  # noqa: E402
import unicodedata  # noqa: E402

LAYER_CODE = {"river": "f", "coastal": "c"}
SCEN_CODE = {"current": "c", "mrfs": "m", "hefs": "h"}
BAND_CODE = {"river": {"high": "0010", "medium": "0100", "low": "1000"},
             "coastal": {"high": "0010", "medium": "0200", "low": "1000"}}
UNMAPPED = ("pluvial", "groundwater")
POPULATED = {"PPLC", "PPLA", "PPLA2", "PPLA3", "PPL", "PPLX", "PPLL", "PPLF", "PPLS"}

# words in the claim block -> checker values
HAZ_WORDS = {"river": "river", "fluvial": "river", "coastal": "coastal", "tidal": "coastal",
             "pluvial": "pluvial", "surface water": "pluvial", "groundwater": "groundwater"}
SCEN_WORDS = {"present": "current", "present day": "current", "current": "current",
              "mid-range future": "mrfs", "mid range future": "mrfs", "mrfs": "mrfs",
              "high-end future": "hefs", "high end future": "hefs", "hefs": "hefs", "any": "any"}
REL_WORDS = {"at risk": "at_risk", "not at risk": "not_at_risk"}

# reward settings, frozen before any training run (version r1)
R1 = {
    "score": {"supported": 1.0, "contradicted": -1.5, "hazard_not_mapped": 0.0,
              "place_not_found": -1.0, "place_outside_area": -0.5, "place_ambiguous": -0.25,
              "no_coverage": 0.0},
    "max_claims": 8, "over_max": -0.2,
    "w_info": 0.5, "info_cap": 3,      # distinct places correctly said to be at risk
    "w_spec": 0.2,                     # supported claims that name a scenario
    "w_undeclared": 0.3,               # places named in the text but not declared
    "w_orphan": 0.3,                   # declared places that the text never names
    "no_block": -1.0,
}


# r2 (17 Dec, after probes on r1, before any training): mapped flood areas are where towns
# are, so most covered places are exposed (Cork river b=0.90, Dublin 0.55). Under r1 a policy
# with no knowledge that writes "<target> at risk" scored +0.51, above every real 8B draft, and
# four random places "at risk" scored +0.47. r2 pays only for knowledge beyond the base rate b
# of the council (share of covered populated places exposed for that hazard and scenario):
#   "at risk"      right +2(1-b)   wrong -2b      -> blind guessing earns exactly 0
#   "not at risk"  right +2b       wrong -4(1-b)  -> blind reassurance loses (false all-clear
#                                                   costs twice the miss)
# Distinct places add up (at most 4), so more true, checkable places pay more.
R2 = {
    "mode": "base_rate", "b_clip": (0.05, 0.95), "false_clear": 2.0,
    "score": {"hazard_not_mapped": 0.0, "place_not_found": -1.0, "place_outside_area": -0.5,
              "place_ambiguous": -0.25, "no_coverage": 0.0},
    "max_places": 4, "max_claims": 8, "over_max": -0.2,
    "w_spec": 0.2, "w_undeclared": 0.5, "w_orphan": 0.5, "no_block": -1.0,
}


def claim_score(cfg: dict, checker: "TableChecker", c: dict, label: str, reason: str) -> float:
    if label == "unverifiable":
        return cfg["score"][reason]
    if cfg.get("mode") != "base_rate":
        return cfg["score"][label]
    lo, hi = cfg["b_clip"]
    b = min(hi, max(lo, checker.base_rate(c["hazard"], c["scenario"])))
    if c["relation"] == "at_risk":
        return 2 * (1 - b) if label == "supported" else -2 * b
    return 2 * b if label == "supported" else -2 * cfg["false_clear"] * (1 - b)


def norm(name: str) -> str:
    """Same normalisation as geo.norm (tests check they agree)."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ").replace("'", "")
    s = re.sub(r"\b(co|county|city|town|village|the)\b\.?", " ", s)
    s = re.sub(r"\bst\b\.?", "saint", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


_QUALIFIER = re.compile(
    r"\s*(,\s*(co\.?|county)\s+[a-z' -]+|,\s*(ireland|eire|cork|dublin)|\([^)]*\))\s*$", re.I)


def strip_qualifiers(query: str) -> str:
    prev = None
    q = query.strip()
    while prev != q:
        prev, q = q, _QUALIFIER.sub("", q).strip()
    return q or query


def _layer_keys(hazard: str, scenario: str, band: str = "any") -> list[str]:
    hz = list(LAYER_CODE) if hazard == "any" else [hazard]
    sc = list(SCEN_CODE) if scenario == "any" else [scenario]
    bd = ("high", "medium", "low") if band == "any" else [band]
    return [f"{LAYER_CODE[h]}_{SCEN_CODE[s]}_{BAND_CODE[h][b]}" for h in hz for s in sc for b in bd]


class TableChecker:
    def __init__(self, table: dict, national: frozenset, min_frac: float | None = None):
        """min_frac None: the checker's rule (footprint touches the extent). A number: the
        place counts as exposed to a layer only when at least that share of it is under it."""
        self.places = table["places"]
        self.national = national
        self.min_frac = min_frac
        self._b: dict = {}

    def exposed(self, rec: dict) -> set[str]:
        if self.min_frac is None:
            return set(rec["exposed"])
        return {k for k, f in rec.get("frac", {}).items() if f >= self.min_frac and k in rec["exposed"]}

    def base_rate(self, hazard: str, scenario: str) -> float:
        """Share of covered, populated places exposed for this hazard and scenario (any band)."""
        if (hazard, scenario) not in self._b:
            keys = set(_layer_keys(hazard, scenario, "any"))
            recs = [self.places[k] for k in self.populated_keys()]
            exp = sum(bool(keys & self.exposed(r)) for r in recs)
            cov = sum(bool(keys & self.exposed(r)) or r["covered"] for r in recs)
            self._b[(hazard, scenario)] = exp / cov if cov else 0.5
        return self._b[(hazard, scenario)]

    def check(self, place: str, relation: str = "at_risk", hazard: str = "any",
              scenario: str = "any", band: str = "any") -> tuple[str, str]:
        if hazard in UNMAPPED:
            return "unverifiable", "hazard_not_mapped"
        key = norm(strip_qualifiers(place))
        rec = self.places.get(key)
        if rec is None:
            return "unverifiable", "place_outside_area" if key in self.national else "place_not_found"
        if rec["status"] != "found":
            return "unverifiable", f"place_{rec['status']}"
        exposed = bool(set(_layer_keys(hazard, scenario, band)) & self.exposed(rec))
        if exposed:
            return ("supported" if relation == "at_risk" else "contradicted"), "footprint"
        if rec["covered"]:
            return ("contradicted" if relation == "at_risk" else "supported"), "mapped"
        return "unverifiable", "no_coverage"

    def populated_keys(self) -> set[str]:
        return {k for k, r in self.places.items()
                if r["status"] == "found" and r.get("fcode") in POPULATED and len(k) >= 4}


_CLAIM_LINE = re.compile(
    r"^\W*place\s*:\s*(?P<place>[^|]+?)\s*\|\s*hazard\s*:\s*(?P<hazard>[^|]+?)\s*\|\s*"
    r"scenario\s*:\s*(?P<scenario>[^|]+?)\s*\|\s*relation\s*:\s*(?P<relation>[^|]+?)\s*$", re.I)


def split_block(text: str) -> tuple[str, list[str] | None]:
    """(prose, claim lines) or (text, None) when there is no CLAIMS line."""
    lines = text.strip().splitlines()
    for i, line in enumerate(lines):
        if re.fullmatch(r"\W*claims\W*", line.strip(), re.I):
            return "\n".join(lines[:i]), [x for x in lines[i + 1:] if x.strip()]
    return text, None


def parse_claims(lines: list[str]) -> tuple[list[dict], int]:
    """Valid typed claims and the number of lines that did not parse."""
    out, bad = [], 0
    for line in lines:
        m = _CLAIM_LINE.match(line.strip())
        if not m:
            bad += 1
            continue
        h = HAZ_WORDS.get(m["hazard"].strip().lower())
        s = SCEN_WORDS.get(m["scenario"].strip().lower())
        r = REL_WORDS.get(m["relation"].strip().lower())
        if not (h and s and r):
            bad += 1
            continue
        out.append({"place": m["place"].strip(), "hazard": h, "scenario": s, "relation": r})
    return out, bad


def named_places(prose: str, keys: set[str], max_n: int = 4) -> set[str]:
    """Gazetteer places named in the prose: capitalised word runs whose normalised form is a
    populated-place name of the council (longest match first)."""
    found = set()
    for run in re.findall(r"[A-Z][\w'’-]*(?:\s+(?:[A-Z][\w'’-]*|na|an|on|of|the|de))*", prose):
        words = run.split()
        i = 0
        while i < len(words):
            for n in range(min(max_n, len(words) - i), 0, -1):
                k = norm(" ".join(words[i:i + n]))
                if k in keys:
                    found.add(k)
                    i += n
                    break
            else:
                i += 1
    return found


def score(text: str, checker: TableChecker, target: str, cfg: dict = R1,
          keys: set[str] | None = None) -> dict:
    prose, lines = split_block(text)
    if lines is None:
        return {"reward": cfg["no_block"], "n_claims": 0, "verdicts": [], "bad_lines": 0,
                "reason": "no_block"}
    claims, bad = parse_claims(lines)
    if not claims:
        return {"reward": cfg["no_block"], "n_claims": 0, "verdicts": [], "bad_lines": bad,
                "reason": "no_valid_claims"}
    over = max(0, len(claims) - cfg["max_claims"])
    claims = claims[:cfg["max_claims"]]
    verdicts, scores = [], []
    for c in claims:
        label, reason = checker.check(c["place"], c["relation"], c["hazard"], c["scenario"])
        verdicts.append({**c, "label": label, "reason": reason})
        scores.append(claim_score(cfg, checker, c, label, reason))
    faith = sum(scores) / len(scores)
    if cfg.get("mode") == "base_rate":
        per_place: dict[str, list[float]] = {}
        for c, sc in zip(claims, scores):
            per_place.setdefault(norm(strip_qualifiers(c["place"])), []).append(sc)
        places = list(per_place.values())[:cfg["max_places"]]
        total = sum(sum(v) / len(v) for v in places)
    sup_risk = {norm(strip_qualifiers(v["place"])) for v in verdicts
                if v["label"] == "supported" and v["relation"] == "at_risk"}
    info = min(len(sup_risk), cfg.get("info_cap", 3)) / cfg.get("info_cap", 3)
    sup = [v for v in verdicts if v["label"] == "supported"]
    spec = sum(v["scenario"] != "any" for v in sup) / len(sup) if sup else 0.0
    keys = checker.populated_keys() if keys is None else keys
    declared = {norm(strip_qualifiers(c["place"])) for c in claims}
    named = named_places(prose, keys)
    undeclared = len(named - declared) / max(1, len(named))
    prose_n = " " + norm(prose) + " "
    orphan = sum(f" {d} " not in prose_n for d in declared) / len(declared)
    base = total if cfg.get("mode") == "base_rate" else faith + cfg["w_info"] * info
    reward = (base + cfg["w_spec"] * spec
              - cfg["w_undeclared"] * undeclared - cfg["w_orphan"] * orphan
              + (cfg["over_max"] if over else 0.0))
    return {"reward": round(reward, 4), "faith": round(faith, 4), "info": round(info, 4),
            "spec": round(spec, 4), "undeclared": round(undeclared, 4), "orphan": round(orphan, 4),
            "n_claims": len(claims), "bad_lines": bad, "over": over, "verdicts": verdicts,
            "target_declared": norm(strip_qualifiers(target)) in declared}
# ==================================================================== end pure python


def main():
    from . import geo
    ap = argparse.ArgumentParser(description="build the per-council place tables for the reward")
    ap.add_argument("areas", nargs="*", default=list(geo.ALL_AREAS))
    ap.add_argument("--force", action="store_true", help="rebuild tables that already exist")
    a = ap.parse_args()
    write_tables(a.areas, a.force)


if __name__ == "__main__":
    main()
