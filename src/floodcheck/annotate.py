"""Independent labels for drafted claims from a vision LLM that reads claim cards.

The annotator only looks: each card is a text file plus a rendered map, and the rules forbid
code, GIS tools and web search. It never sees the checker's verdict, the drafting condition
or the drafting model. Three labels per claim:

  L1 extraction  is the claim tuple faithful to the sentence?      yes / no
  L2 place       is the marked place the one the sentence means?   yes / no / unsure
  L3 evidence    does the map support the claim?                   supported / contradicted / unverifiable

Quality controls mixed into every batch: hidden benchmark items with exact labels, and a
share of claims shown twice under different card ids for self-consistency.

    python -m floodcheck.annotate cards --eval main        # sample, render, write batches
    python -m floodcheck.annotate prompt                   # the frozen rules text
    python -m floodcheck.annotate score --eval main        # parse answers, agreement scores

Cards contain rendered OPW flood extents, which are CC BY-NC-ND: they stay under outputs/
(never committed) and are only shown to the annotator, not published.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import evaluate, geo, plans
from .checker import UNMAPPED_HAZARDS, Claim

OUT = geo.ROOT / "outputs" / "annotation"
SEED = 2027
N_DRAFTED = 360  # drafted claims per eval, stratified by area x condition x checker verdict
GOLD_SHARE = 0.15
REPEAT_SHARE = 0.10
BATCH = 20
VIEW_M = 1500  # map margin around the place footprint
HAZARD_COLOURS = {"river": ("#08306b", "#2171b5", "#9ecae1"), "coastal": ("#00441b", "#238b45", "#a1d99b")}
BANDS = ("high", "medium", "low")
BAND_WORDS = {"river": {"high": "10% annual chance", "medium": "1% annual chance", "low": "0.1% annual chance"},
              "coastal": {"high": "10% annual chance", "medium": "0.5% annual chance", "low": "0.1% annual chance"}}
SCEN_WORDS = {"current": "present day", "mrfs": "mid-range future scenario", "hefs": "high-end future scenario"}

RULES = """You are labelling claims about flood risk in Irish places. Each claim card is a pair of
files in this folder: card_XXX.json (text) and card_XXX.png (a map). Read both for every card id
listed below.

Rules, all strict:
1. Judge only from the card: its text, its map image and its plan passage. Do not write, run
   or ask for code, scripts, GIS operations or tools of any kind, other than opening the card
   files. No web search. Do not create or edit any file.
2. Decide by looking at the map and reading the text, the way a human planner would.
3. Give three labels per card:
   L1 extraction: does the claim tuple say the same thing as the sentence? yes or no.
      The sentence comes from the text named in "written_for", so "the area", "the town" or
      "it" refers to that place.
   L2 place: is the outlined, marked place the place the sentence is about? yes, no or unsure
   L3 evidence: given the map, is the claim supported, contradicted or unverifiable?
      - an "at_risk" claim is supported when the marked place outline touches a drawn flood
        extent of the stated hazard, scenario and band; contradicted when the place lies inside
        the dashed coverage outline and no such extent touches it; unverifiable when the place
        lies outside the coverage outline, or the hazard is not drawn on these maps
        (pluvial or groundwater flooding).
      - a "not_at_risk" claim is the reverse: contradicted when an extent touches the place,
        supported when the place is covered and no extent touches it.
      - "any" in the tuple means any of the drawn layers counts.
4. Give a one-line reason for each label that cites what is visible, for example
   "outline overlaps the mid-blue river extent".
5. If the image is unclear, answer unverifiable or unsure. Never guess.
6. Answer with strict JSON only, no prose around it: a list with one object per card,
   [{"card": "card_001", "L1": "yes", "L1_reason": "...", "L2": "yes", "L2_reason": "...",
     "L3": "supported", "L3_reason": "..."}, ...]
"""


def claim_text(c: dict) -> str:
    return (f"place={c['place']}; relation={c['relation']}; hazard={c['hazard']}; "
            f"scenario={c['scenario']}; band={c['band']}")


def _latlon(pt) -> tuple[float, float]:
    import geopandas as gpd
    p = gpd.GeoSeries([pt], crs=geo.CRS).to_crs(4326).iloc[0]
    return round(p.y, 5), round(p.x, 5)


def passage(area: str, place: str) -> str:
    hits = plans.search(area, f"{place} flood flooding risk", k=1)
    if not hits:
        return ""
    c = hits[0][0]
    return f"[p. {c.page}] {c.text[:900]}"


def render(card_id: str, claim: Claim, area: str, out: Path) -> dict | None:
    """Map image for one card. Returns the card's location text, or None if the place cannot
    be located (such claims are not annotated: there is nothing to look at)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    place = geo.geocode(claim.place, area)
    if place.status != "found":
        return None
    fp = place.footprint
    x0, y0, x1, y1 = fp.buffer(VIEW_M).bounds
    from shapely.geometry import box
    view = box(x0, y0, x1, y1)
    fig, ax = plt.subplots(figsize=(7, 8.2), dpi=110)
    handles = []
    afa = geo.afa_coverage(area)
    afa = afa[afa.intersects(view)]
    if len(afa):
        afa.clip(view).boundary.plot(ax=ax, color="#555555", linewidth=1.2, linestyle="--")
    handles.append(Line2D([], [], color="#555555", linestyle="--", label="detailed map coverage"))
    hazards = [] if claim.hazard in UNMAPPED_HAZARDS else (
        list(geo.HAZARDS) if claim.hazard == "any" else [claim.hazard])
    scenarios = list(geo.SCENARIOS) if claim.scenario == "any" else [claim.scenario]
    bands = list(BANDS) if claim.band == "any" else [claim.band]
    for h in hazards:
        for b in reversed(BANDS):  # low (widest) first, high on top
            if b not in bands:
                continue
            colour = HAZARD_COLOURS[h][BANDS.index(b)]
            drawn = False
            for s in scenarios:
                layer = geo.flood_layer(area, h, s, b)
                layer = layer.iloc[sorted(layer.sindex.query(view, predicate="intersects"))]
                if len(layer):
                    layer.clip(view).plot(ax=ax, color=colour, alpha=0.55, linewidth=0)
                    drawn = True
            if drawn:
                scen = "any scenario" if len(scenarios) > 1 else SCEN_WORDS[scenarios[0]]
                handles.append(Patch(color=colour, alpha=0.55, label=f"{h} flood, {BAND_WORDS[h][b]}, {scen}"))
    import geopandas as gpd
    gpd.GeoSeries([fp], crs=geo.CRS).boundary.plot(ax=ax, color="#d7301f", linewidth=2)
    ax.plot(place.point.x, place.point.y, marker="*", color="#d7301f", markersize=16, markeredgecolor="k")
    handles.append(Line2D([], [], color="#d7301f", marker="*", label=f"{place.name} (outline and marker)"))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_aspect("equal")
    bar = 1000 if (x1 - x0) > 4000 else 500
    bx, by = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([bx, bx + bar], [by, by], color="k", linewidth=3)
    ax.text(bx + bar / 2, by + 0.015 * (y1 - y0), f"{bar} m", ha="center")
    if not hazards:
        ax.set_title("No flood layer for this hazard on these maps", fontsize=10)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"{card_id}.png")
    plt.close(fig)
    lat, lon = _latlon(place.point)
    return {"located_as": place.name, "lat": lat, "lon": lon, "council_area": geo.AREAS[area]["label"]}


def sample(claims: list[dict], bench: list[dict], n: int = N_DRAFTED, seed: int = SEED) -> list[dict]:
    """Stratified drafted claims (area x condition x checker verdict), hidden gold items and
    repeats. Each entry: card id, kind (drafted | gold | repeat), source id, claim, sentence."""
    rng = random.Random(f"{seed}-annotate")
    ok = [c for c in claims if c.get("status") == "ok" and c.get("evidence", {}).get("place_status") == "found"]
    strata = defaultdict(list)
    for c in ok:
        strata[(c["area"], c["condition"], c["verdict"])].append(c)
    per = max(1, n // max(1, len(strata)))
    picked = []
    for key in sorted(strata):
        pool = strata[key][:]
        rng.shuffle(pool)
        picked += pool[:per]
    rest = [c for c in ok if c not in picked]
    rng.shuffle(rest)
    picked += rest[:max(0, n - len(picked))]
    entries = [{"kind": "drafted", "source": f"{c['extract_id']}-k{c['k']}", "area": c["area"],
                "claim": c["claim"], "sentence": c["sentence"], "target": c["target"]} for c in picked]
    gold = [b for b in bench if b["gold"] in evaluate.LABELS]
    rng.shuffle(gold)
    entries += [{"kind": "gold", "source": b["id"], "area": b["area"], "gold": b["gold"],
                 "claim": {k: b[k] for k in ("place", "relation", "hazard", "scenario", "band")},
                 "sentence": b["text"], "target": b["place"]} for b in gold[:round(GOLD_SHARE * len(picked))]]
    repeats = rng.sample(entries[:len(picked)], round(REPEAT_SHARE * len(picked)))
    entries += [e | {"kind": "repeat"} for e in repeats]
    rng.shuffle(entries)
    for i, e in enumerate(entries, 1):
        e["card"] = f"card_{i:03d}"
    return entries


def build(name: str, claims: list[dict], bench: list[dict]) -> Path:
    root = OUT / name
    entries = sample(claims, bench)
    kept = []
    for i in range(0, len(entries), BATCH):
        bdir = root / f"batch_{i // BATCH + 1:02d}"
        bdir.mkdir(parents=True, exist_ok=True)
        for e in entries[i:i + BATCH]:
            loc = render(e["card"], Claim(**e["claim"]), e["area"], bdir)
            if loc is None:
                continue
            card = {"card": e["card"], "written_for": f"a flood adaptation action for {e['target']}, "
                    f"{geo.AREAS[e['area']]['label']}", "sentence": e["sentence"], "claim_tuple": claim_text(e["claim"]),
                    "place_location": loc, "plan_passage": passage(e["area"], e["claim"]["place"])}
            (bdir / f"{e['card']}.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
            kept.append(e | {"batch": bdir.name})
    # the key stays outside the batch folders, so the annotator never sees it
    (root / "key.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in kept), encoding="utf-8")
    return root


def batch_prompt(bdir: Path) -> str:
    ids = sorted(p.stem for p in bdir.glob("card_*.json"))
    return RULES + "\nCard ids in this batch: " + ", ".join(ids) + "\n"


JSON_LIST = re.compile(r"\[\s*\{.*\}\s*\]", re.S)
L1, L2 = ("yes", "no"), ("yes", "no", "unsure")


def parse_answer(text: str) -> list[dict]:
    m = JSON_LIST.search(text or "")
    if not m:
        return []
    try:
        rows = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict):
            continue
        lab = {k: str(r.get(k, "")).strip().lower() for k in ("L1", "L2", "L3")}
        if lab["L1"] in L1 and lab["L2"] in L2 and lab["L3"] in evaluate.LABELS and str(r.get("card", "")).startswith("card_"):
            out.append({"card": r["card"], **lab, "L3_reason": r.get("L3_reason", "")})
    return out


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if not n:
        return math.nan
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return math.nan if pe == 1 else (po - pe) / (1 - pe)


def score(key: list[dict], answers: dict[str, dict], checker: dict[str, str]) -> dict:
    """key: card entries; answers: card -> parsed labels; checker: drafted source id -> verdict."""
    got = [e | answers[e["card"]] for e in key if e["card"] in answers]
    gold = [g for g in got if g["kind"] == "gold"]
    drafted = [g for g in got if g["kind"] == "drafted"]
    first = {g["source"]: g for g in drafted}
    rep = [(first[g["source"]]["L3"], g["L3"]) for g in got if g["kind"] == "repeat" and g["source"] in first]
    clean = [g for g in drafted if g["L1"] == "yes" and g["L2"] == "yes"]
    ann = [g["L3"] for g in clean]
    chk = [checker[g["source"]] for g in clean]
    return {
        "cards": len(key), "answered": len(got),
        "gold_n": len(gold), "gold_accuracy": evaluate.accuracy([(g["gold"], g["L3"]) for g in gold]) if gold else math.nan,
        "repeat_n": len(rep), "self_agreement": sum(a == b for a, b in rep) / len(rep) if rep else math.nan,
        "drafted_n": len(drafted),
        "extraction_faithful": sum(g["L1"] == "yes" for g in drafted) / len(drafted) if drafted else math.nan,
        "place_correct": sum(g["L2"] == "yes" for g in drafted) / len(drafted) if drafted else math.nan,
        "place_unsure": sum(g["L2"] == "unsure" for g in drafted) / len(drafted) if drafted else math.nan,
        "checker_vs_annotator": evaluate.label_scores(ann, chk) | {"kappa": kappa(ann, chk)},
    }


def collect(root: Path) -> dict[str, dict]:
    answers = {}
    for bdir in sorted(root.glob("batch_*")):
        for md in sorted(bdir.glob("agy_*.md")):  # later answers overwrite earlier ones
            for r in parse_answer(md.read_text(encoding="utf-8", errors="replace")):
                if (bdir / f"{r['card']}.json").exists():
                    answers[r["card"]] = r
    return answers


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["cards", "prompt", "score"])
    ap.add_argument("--eval", default="main", help="eval name in outputs/eval with claims.jsonl")
    ap.add_argument("--batch", help="prompt: a batch folder")
    a = ap.parse_args(argv)
    from . import report
    root = OUT / a.eval
    if a.step == "prompt":
        print(batch_prompt(Path(a.batch)) if a.batch else RULES)
        return 0
    if a.step == "cards":
        claims = [json.loads(line) for line in (report.EVAL / a.eval / "claims.jsonl").open(encoding="utf-8")]
        r = build(a.eval, claims, report.bench_items())
        print(r, sum(1 for _ in (r / "key.jsonl").open(encoding="utf-8")), "cards")
        return 0
    key = [json.loads(line) for line in (root / "key.jsonl").open(encoding="utf-8")]
    claims = [json.loads(line) for line in (report.EVAL / a.eval / "claims.jsonl").open(encoding="utf-8")]
    checker = {f"{c['extract_id']}-k{c['k']}": c["verdict"] for c in claims if c.get("status") == "ok"}
    res = score(key, collect(root), checker)
    (report.EVAL / a.eval / "annotation.json").write_text(json.dumps(report._jsonable(res), indent=1), encoding="utf-8")
    print(json.dumps(report._jsonable({k: v for k, v in res.items() if k != "checker_vs_annotator"}), indent=1))
    cv = res["checker_vs_annotator"]
    print("checker vs annotator: n", cv["n"], "accuracy", cv["accuracy"], "kappa", cv["kappa"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
