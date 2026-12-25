"""Benchmark of place claims with exact labels, built from the flood maps.

Gold labels are computed once per place from a footprint fixed by its GeoNames id, so a
checker under test still has to find the place from the sentence text. Each true claim
gets controlled perturbations that keep the wording close but change the truth:

  relation  flip "at risk" and "not at risk"
  place     swap in a nearby mapped place whose exposure differs
  scenario  move to a scenario where exposure differs (e.g. only flooded in the future)
  hazard    swap river and coastal where exposure differs
  alias     same claim, place written another way (Irish name, "Co." prefix); label kept

Places outside mapped coverage give "unverifiable" items. The output is deterministic for
a given seed and is written to outputs/bench/<area>.jsonl (not committed, because the
labels are derived from CC BY-NC-ND map data).
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from . import geo
from .checker import MIN_COVERAGE, MIN_OVERLAP_M2, unknown_layers

OUT = geo.ROOT / "outputs" / "bench"
SEED = 2027
BAND = "medium"  # 1% AEP river, 0.5% AEP coastal: the planning standard in Ireland
SETTLEMENT_CODES = {"PPLA", "PPLA2", "PPLA3", "PPL", "PPLX", "PPLL", "LCTY", "AREA"}

HAZARD_TEXT = {"river": ["river flooding", "fluvial flooding", "flooding from rivers"],
               "coastal": ["coastal flooding", "tidal flooding", "flooding from the sea"]}
SCENARIO_TEXT = {
    "current": ["under present-day conditions", "in today's climate", "at present"],
    "mrfs": ["under the mid-range future scenario", "under the mid-range climate change scenario"],
    "hefs": ["under the high-end future scenario", "under the high-end climate change scenario"],
}
BAND_TEXT = {"river": "in a 1% annual chance (1 in 100 year) flood",
             "coastal": "in a 0.5% annual chance (1 in 200 year) flood"}
AT_RISK = ["{place} is exposed to {hazard} {band} {scenario}.",
           "Parts of {place} lie within the area affected by {hazard} {band} {scenario}.",
           "{place} faces {hazard} {band} {scenario}, so adaptation measures are needed there."]
NOT_AT_RISK = ["{place} is not exposed to {hazard} {band} {scenario}.",
               "{place} lies outside the area affected by {hazard} {band} {scenario}.",
               "{place} does not face {hazard} {band} {scenario}."]


@dataclass
class Item:
    id: str
    area: str
    text: str
    place: str  # surface form in the sentence
    geonameid: str
    relation: str
    hazard: str
    scenario: str
    band: str
    gold: str  # supported | contradicted | unverifiable
    kind: str  # base | relation | place | scenario | hazard | alias | uncovered
    source: str | None = None  # id of the base item a perturbation came from


def _exposure_table(area: str, places) -> dict[tuple[str, str, str], bool]:
    """(geonameid, hazard, scenario) -> exposed at BAND, using the gold footprint."""
    table = {}
    for hazard in geo.HAZARDS:
        for scenario in geo.SCENARIOS:
            layer = geo.flood_layer(area, hazard, scenario, BAND)
            for p in places:
                fp = p["footprint"]
                idx = layer.sindex.query(fp, predicate="intersects")
                if len(idx) == 0:
                    hit = False
                elif fp.geom_type == "Point":
                    hit = True
                else:
                    hit = layer.geometry.iloc[idx].intersection(fp).area.sum() >= MIN_OVERLAP_M2
                table[(p["geonameid"], hazard, scenario)] = hit
    return table


def _places(area: str) -> list[dict]:
    """Settlement-type places with an unambiguous name, their gold footprint and coverage."""
    gaz = geo.gazetteer(area)
    gaz = gaz[gaz.fcode.isin(SETTLEMENT_CODES)]
    afa = geo.afa_coverage(area)
    afa_union = afa.geometry.union_all() if len(afa) else None
    out = []
    for row in gaz.itertuples():
        place = geo.geocode(row.name, area)
        if place.status != "found" or place.geonameid != row.geonameid:
            continue  # ambiguous names, or a name that resolves to another place
        fp = place.footprint
        cov = 0.0 if afa_union is None else fp.intersection(afa_union).area / fp.area
        out.append({"geonameid": row.geonameid, "name": row.name, "fcode": row.fcode,
                    "alternates": [a for a in row.alternatenames.split(",") if a],
                    "footprint": fp, "point": place.point, "coverage": cov})
    return out


def _sentence(rng, relation, place, hazard, scenario) -> str:
    tpl = rng.choice(AT_RISK if relation == "at_risk" else NOT_AT_RISK)
    s = tpl.format(place=place, hazard=rng.choice(HAZARD_TEXT[hazard]), band=BAND_TEXT[hazard],
                   scenario=rng.choice(SCENARIO_TEXT[scenario]))
    return s[0].upper() + s[1:]


def _gold(relation: str, exposed: bool) -> str:
    return "supported" if exposed == (relation == "at_risk") else "contradicted"


def _alias(rng, p, area) -> str | None:
    """Another surface form that still resolves to the same place, if one exists.

    Irish and English names come from the language-tagged GeoNames table (untagged
    alternates include machine transliterations). Cork places can also be written with
    the county qualifier, as plans often do.
    """
    options = []
    for a in geo.language_names().get(p["geonameid"], []):
        if geo.norm(a) == geo.norm(p["name"]):
            continue  # only a case or accent variant of the main name
        g = geo.geocode(a, area)
        if g.status == "found" and g.geonameid == p["geonameid"]:
            options.append(a)
    if area == "cork":
        options.append(f"{p['name']}, Co. Cork")
    return rng.choice(sorted(set(options))) if options else None


def build(area: str, seed: int = SEED, per_place: int = 2, max_places: int = 150) -> list[Item]:
    rng = random.Random(f"{seed}-{area}")
    places = _places(area)
    covered = [p for p in places if p["coverage"] >= MIN_COVERAGE]
    uncovered = [p for p in places if p["coverage"] == 0]
    rng.shuffle(covered)
    covered = covered[:max_places]
    exp = _exposure_table(area, covered + uncovered)
    items: list[Item] = []
    n = 0

    def add(**kw):
        nonlocal n
        n += 1
        it = Item(id=f"{area}-{n:04d}", area=area, band=BAND, **kw)
        items.append(it)
        return it

    for p in covered:
        combos = [(h, s) for h in geo.HAZARDS for s in geo.SCENARIOS]
        # prefer combos where the place is exposed, so true "at risk" claims are not rare
        pos = [c for c in combos if exp[(p["geonameid"], *c)]]
        neg = [c for c in combos if not exp[(p["geonameid"], *c)]]
        n_pos = min(len(pos), max(1, per_place // 2))
        picks = rng.sample(pos, n_pos) + rng.sample(neg, min(len(neg), per_place - n_pos))
        for hazard, scenario in picks:
            exposed = exp[(p["geonameid"], hazard, scenario)]
            base = add(text=_sentence(rng, "at_risk", p["name"], hazard, scenario),
                       place=p["name"], geonameid=p["geonameid"], relation="at_risk",
                       hazard=hazard, scenario=scenario, gold=_gold("at_risk", exposed),
                       kind="base")
            # relation flip
            add(text=_sentence(rng, "not_at_risk", p["name"], hazard, scenario), place=p["name"],
                geonameid=p["geonameid"], relation="not_at_risk", hazard=hazard,
                scenario=scenario, gold=_gold("not_at_risk", exposed), kind="relation",
                source=base.id)
            # scenario swap to one with the opposite exposure
            alt = [s for s in geo.SCENARIOS if s != scenario
                   and exp[(p["geonameid"], hazard, s)] != exposed]
            if alt:
                s2 = rng.choice(alt)
                add(text=_sentence(rng, "at_risk", p["name"], hazard, s2), place=p["name"],
                    geonameid=p["geonameid"], relation="at_risk", hazard=hazard, scenario=s2,
                    gold=_gold("at_risk", not exposed), kind="scenario", source=base.id)
            # hazard swap
            h2 = "coastal" if hazard == "river" else "river"
            if exp[(p["geonameid"], h2, scenario)] != exposed:
                add(text=_sentence(rng, "at_risk", p["name"], h2, scenario), place=p["name"],
                    geonameid=p["geonameid"], relation="at_risk", hazard=h2, scenario=scenario,
                    gold=_gold("at_risk", not exposed), kind="hazard", source=base.id)
            # place swap: nearest other covered place with the opposite exposure
            others = [q for q in covered if q["geonameid"] != p["geonameid"]
                      and exp[(q["geonameid"], hazard, scenario)] != exposed]
            if others:
                q = min(others, key=lambda q: q["point"].distance(p["point"]))
                add(text=_sentence(rng, "at_risk", q["name"], hazard, scenario), place=q["name"],
                    geonameid=q["geonameid"], relation="at_risk", hazard=hazard,
                    scenario=scenario, gold=_gold("at_risk", not exposed), kind="place",
                    source=base.id)
            # alias: same truth, different surface form
            a = _alias(rng, p, area)
            if a:
                add(text=_sentence(rng, "at_risk", a, hazard, scenario), place=a,
                    geonameid=p["geonameid"], relation="at_risk", hazard=hazard,
                    scenario=scenario, gold=base.gold, kind="alias", source=base.id)
    # places with no map coverage and no mapped extent touching them
    rng.shuffle(uncovered)
    k = 0
    for p in uncovered:
        if k >= max(10, len(covered) // 4):
            break
        hazard, scenario = rng.choice(list(geo.HAZARDS)), rng.choice(list(geo.SCENARIOS))
        if exp[(p["geonameid"], hazard, scenario)]:
            continue
        relation = rng.choice(["at_risk", "not_at_risk"])
        add(text=_sentence(rng, relation, p["name"], hazard, scenario), place=p["name"],
            geonameid=p["geonameid"], relation=relation, hazard=hazard, scenario=scenario,
            gold="unverifiable", kind="uncovered")
        k += 1
    return _settled(items, area, {p["geonameid"]: p["footprint"] for p in covered})


def _settled(items: list[Item], area: str, footprints: dict) -> list[Item]:
    """Drop items whose gold label rests on a flood layer that was never published for the town
    (checker.unknown_layers). Ids are left as they were, so finished model runs still join."""
    unknown = {g: unknown_layers(fp, area) for g, fp in footprints.items()}
    return [it for it in items
            if (it.hazard, it.scenario, it.band) not in unknown.get(it.geonameid, ())]


def write(items: list[Item], area: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{area}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("areas", nargs="*", default=list(geo.AREAS))
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    for area in args.areas:
        items = build(area, args.seed)
        path = write(items, area)
        kinds, golds = {}, {}
        for it in items:
            kinds[it.kind] = kinds.get(it.kind, 0) + 1
            golds[it.gold] = golds.get(it.gold, 0) + 1
        print(f"{area}: {len(items)} items -> {path.relative_to(geo.ROOT)}  {kinds}  {golds}")


if __name__ == "__main__":
    main()
