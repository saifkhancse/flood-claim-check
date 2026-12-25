"""Build the model requests for drafting, claim extraction and self-verification.

Requests are plain chat messages in JSONL, so the same GPU job runs every stage with any
open model. Prompts live in prompts/*.txt and are frozen: changing one changes the
prompt hash stored with every request.

  draft      C0 no plan text | C1 plan passages with pages | C2 passages + flood map lookup
  extract    draft text -> claim tuples (JSON)
  selfcheck  claim sentence -> supported / contradicted / unverifiable, without (S0) or
             with (S1) plan passages: the baselines the map checker is compared against
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from . import bench, geo, plans
from .checker import Claim, check

PROMPTS = geo.ROOT / "prompts"
OUT = geo.ROOT / "outputs" / "requests"
SEED = 2027
N_PLACES = 40
K_PASSAGES = 5
CONDITIONS = ("c0", "c1", "c2")


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").strip()


def prompt_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(PROMPTS.glob("*.txt")):
        h.update(p.name.encode() + p.read_text(encoding="utf-8").replace("\r\n", "\n").encode())
    return h.hexdigest()[:12]


def council(area: str) -> str:
    return {"cork": "Cork County Council", "dublin": "Dublin City Council"}[area]


TOWN_CODES = {"PPLA", "PPLA2", "PPLA3", "PPLX"}  # admin seats and named city neighbourhoods


def _is_town(p: dict, area: str) -> bool:
    """A place a planner would write an action for: a CSO urban area, an admin seat or a
    named neighbourhood with at least one alternate name (drops GeoNames noise such as
    misspelt duplicates and single housing estates). Excludes rural townlands."""
    if geo.geocode(p["name"], area).footprint_kind == "urban_area":
        return True
    return p["fcode"] in TOWN_CODES and (p["fcode"] != "PPLX" or bool(p["alternates"]))


def flood_named(area: str) -> set[str]:
    """Places the plan names on a page that also talks about flooding (skips, for example,
    landfill addresses in an emissions table)."""
    flood_pages = {c.page for c in plans.chunks(area) if "flood" in c.text.lower()}
    return {n for n, pages in plans.place_mentions(area).items() if flood_pages & set(pages)}


def targets(area: str, n: int = N_PLACES, seed: int = SEED) -> list[str]:
    """Places to draft for: every place the plan names in a flooding context (mapped or
    not), then towns inside the mapped areas, alternating exposed and not exposed at the
    medium band."""
    rng = random.Random(f"{seed}-{area}-targets")
    places = bench._places(area)
    named = flood_named(area)
    chosen = sorted({p["name"] for p in places if p["name"] in named})
    rest = [p for p in places if p["name"] not in chosen and p["coverage"] >= 0.5
            and _is_town(p, area)]
    exp = {p["name"]: check(Claim(p["name"], "at_risk", band="medium"), area).label == "supported"
           for p in rest}
    pos = sorted(k for k, e in exp.items() if e)
    neg = sorted(k for k, e in exp.items() if not e)
    rng.shuffle(pos)
    rng.shuffle(neg)
    while len(chosen) < n and (pos or neg):
        for pool in (pos, neg):
            if pool and len(chosen) < n:
                chosen.append(pool.pop())
    return chosen


def passages_text(area: str, place: str, k: int = K_PASSAGES) -> tuple[str, list[int]]:
    hits = plans.search(area, f"{place} flood flooding risk adaptation river coastal", k=k)
    lines = [f"[p. {c.page}] {c.text}" for c, _ in hits]
    return "\n\n".join(lines), [c.page for c, _ in hits]


SCEN_WORDS = {"current": "present day", "mrfs": "mid-range future scenario",
              "hefs": "high-end future scenario"}
BAND_WORDS = {"river": "1% annual chance", "coastal": "0.5% annual chance"}


def lookup_text(area: str, place: str) -> str:
    """Plain-language result of the flood map lookup given to the model in C2."""
    lines = []
    for hazard in geo.HAZARDS:
        for scenario in geo.SCENARIOS:
            v = check(Claim(place, "at_risk", hazard, scenario, "medium"), area)
            if v.reason.startswith("place_"):
                return f"- {place} could not be matched to a single mapped place."
            state = {"supported": "inside the mapped flood extent",
                     "contradicted": "outside the mapped flood extent",
                     "unverifiable": "not covered by the detailed flood maps"}[v.label]
            if v.reason == "scenario_not_mapped":
                state = "not mapped for this town in this scenario"
            lines.append(f"- {hazard} flooding, {BAND_WORDS[hazard]}, {SCEN_WORDS[scenario]}: {state}")
    return "\n".join(lines)


def _messages(area: str, user: str) -> list[dict]:
    return [{"role": "system", "content": prompt("system").format(council=council(area))},
            {"role": "user", "content": user}]


def draft_requests(area: str) -> list[dict]:
    out = []
    for place in targets(area):
        passages, pages = passages_text(area, place)
        for cond in CONDITIONS:
            user = prompt(f"draft_{cond}").format(place=place, council=council(area),
                                                  passages=passages, lookup=lookup_text(area, place)
                                                  if cond == "c2" else "")
            out.append({"id": f"draft-{area}-{cond}-{geo.norm(place).replace(' ', '_')}",
                        "stage": "draft", "area": area, "place": place, "condition": cond,
                        "shown_pages": pages if cond != "c0" else [],
                        "messages": _messages(area, user)})
    return out


def extract_requests(drafts: list[dict]) -> list[dict]:
    """drafts: joined draft generations (id, area, place, condition, sample, text) plus the
    drafting model under "model"."""
    out = []
    for d in drafts:
        user = prompt("extract").format(place=d["place"], draft=d["text"])
        out.append({"id": d["id"].replace("draft-", "extract-", 1) + f"-{d['model']}-s{d['sample']}",
                    "stage": "extract", "area": d["area"], "place": d["place"],
                    "condition": d["condition"], "draft_model": d["model"],
                    "messages": [{"role": "user", "content": user}], "json": True})
    return out


def selfcheck_requests(rows: list[dict], with_plan: bool) -> list[dict]:
    """rows: dicts with id, area, text (a claim sentence). Benchmark items or drafted claims."""
    out = []
    tag = "s1" if with_plan else "s0"
    for r in rows:
        kw = {"council_area": geo.AREAS[r["area"]]["label"], "sentence": r["text"]}
        if with_plan:
            kw["passages"] = passages_text(r["area"], r.get("place", ""))[0]
        user = prompt("selfcheck_plan" if with_plan else "selfcheck").format(**kw)
        out.append({"id": f"{tag}-{r['id']}", "stage": f"selfcheck_{tag}", "area": r["area"],
                    "item": r["id"], "messages": [{"role": "user", "content": user}], "json": True})
    return out


def claim_id(c: dict) -> str:
    return f"{c['extract_id']}-k{c['k']}"


def selfcheck_draft_requests(claims: list[dict]) -> list[dict]:
    """S0 and S1 on the claims extracted from real drafts (status ok, with a sentence), so
    self-verification is measured on the model's own writing, not only on benchmark items."""
    rows = [{"id": claim_id(c), "area": c["area"], "text": c["sentence"], "place": c["claim"]["place"]}
            for c in claims if c.get("status") == "ok" and c.get("sentence")]
    return selfcheck_requests(rows, False) + selfcheck_requests(rows, True)


def retry_requests(requests: Path, results: Path) -> list[dict]:
    """Requests whose greedy output hit the token cap, to run again with a larger cap."""
    cut = {json.loads(line)["id"] for line in results.open(encoding="utf-8")
           if json.loads(line).get("finish_reason") == "length"}
    return [r for r in map(json.loads, requests.open(encoding="utf-8")) if r["id"] in cut]


def write(rows: list[dict], name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.jsonl"
    ph = prompt_hash()
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({**r, "prompt_hash": ph}, ensure_ascii=False) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["draft", "selfcheck_bench", "extract", "selfcheck_drafts", "retry"])
    ap.add_argument("--run", help="extract: a drafting run in outputs/runs, e.g. draft-qwen3-8b; "
                                  "selfcheck_drafts: the eval name in outputs/eval; retry: a greedy run")
    ap.add_argument("--requests", help="retry: the request file name the run used, e.g. extract-draft-qwen3-8b")
    args = ap.parse_args(argv)
    if args.stage == "retry":
        rows = retry_requests(OUT / f"{args.requests}.jsonl", geo.ROOT / "outputs" / "runs" / args.run / "results.jsonl")
        path = OUT / f"{args.requests}-retry.jsonl"
        with path.open("w", encoding="utf-8") as f:  # keep the original prompt hash
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(path, len(rows))
        return
    if args.stage == "selfcheck_drafts":
        src = geo.ROOT / "outputs" / "eval" / args.run / "claims.jsonl"
        claims = [json.loads(line) for line in src.open(encoding="utf-8")]
        print(write(selfcheck_draft_requests(claims), f"selfcheck_drafts-{args.run}"), len(claims))
        return
    if args.stage == "extract":
        from . import parse
        run = geo.ROOT / "outputs" / "runs" / args.run
        model = json.loads((run / "run_meta.json").read_text(encoding="utf-8"))["model"]
        drafts = [d | {"model": model} for d in parse.join(OUT / "draft.jsonl", run / "results.jsonl")]
        print(write(extract_requests(drafts), f"extract-{args.run}"), len(drafts))
        return
    if args.stage == "draft":
        rows = [r for a in geo.AREAS for r in draft_requests(a)]
        print(write(rows, "draft"), len(rows))
    else:
        items = []
        for a in geo.AREAS:
            items += [json.loads(line) for line in (bench.OUT / f"{a}.jsonl").open(encoding="utf-8")]
        rows = selfcheck_requests(items, False) + selfcheck_requests(items, True)
        print(write(rows, "selfcheck_bench"), len(rows))


if __name__ == "__main__":
    main()
