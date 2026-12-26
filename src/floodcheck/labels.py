"""A small blind labelling page for a person: what does the sentence claim, and does the map back it?

    python -m floodcheck.labels build            -> outputs/labels/index.html (open in a browser)
    python -m floodcheck.labels score FILE.json  -> how the reader and the checker compare

Part 1 shows only the text. Part 2 opens when part 1 is finished and shows the map for the same
claims. The page never holds the reader's fields in part 1 or the checker's verdict anywhere; those
stay in key.jsonl. The maps are OPW extents (CC BY-NC-ND), so the folder stays out of git.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import annotate, geo, parse
from .checker import Claim, check

OUT = geo.ROOT / "outputs" / "labels"
N, REPEATS, SEED = 40, 4, 2027
HAZARD = {"river": "river flooding", "coastal": "flooding from the sea", "pluvial": "flooding from heavy rain",
          "groundwater": "groundwater flooding", "any": "flooding (kind not stated)"}
WHEN = {"current": "at present", "mrfs": "in the mid-range future", "hefs": "in the high-end future", "any": "time not stated"}
BAND = {"high": "10% a year", "medium": "1% or 0.5% a year", "low": "0.1% a year", "any": "chance not stated"}


def plain(c: dict) -> str:
    verb = "is at risk of" if c["relation"] == "at_risk" else "is NOT at risk of"
    return f"{c['place']} {verb} {HAZARD[c['hazard']]}, {WHEN[c['scenario']]}, {BAND[c['band']]}."


def sample(claims: list[dict], n: int = N, seed: int = SEED) -> list[dict]:
    """Equal shares of verdict x (did the stated-only rule change it), one claim per place first.
    Each entry carries the size of its cell, so rates can be weighted back to all claims."""
    rng, cells = random.Random(seed), defaultdict(list)
    for c in claims:
        cells[c["new_verdict"], bool(c["dropped"])].append(c)
    picked, places = [], set()
    pools = {k: rng.sample(v, len(v)) for k, v in sorted(cells.items())}
    while len(picked) < n and any(pools.values()):
        for k, pool in pools.items():
            if not pool or len(picked) >= n:
                continue
            i = next((i for i, c in enumerate(pool) if (c["area"], c["claim"]["place"]) not in places), 0)
            c = pool.pop(i)
            places.add((c["area"], c["claim"]["place"]))
            picked.append(c | {"cell": list(k), "cell_size": len(cells[k])})
    return picked


def _verdict(job: tuple[str, dict]) -> str:
    return check(Claim(**job[1]), job[0]).label


def _draw(job: tuple[str, dict, str]) -> bool:
    return annotate.render(job[0], Claim(**job[1]), job[2], OUT / "maps") is not None


def build() -> Path:
    if (OUT / "key.jsonl").exists():
        raise SystemExit(f"{OUT} already has a sheet, labels may be in progress")
    rows = parse.read_jsonl(geo.ROOT / "outputs" / "eval" / "main" / "claims.jsonl")
    rows = [r for r in rows if r.get("status") == "ok" and r["grounded"] and r["evidence"].get("place_status") == "found"]
    memo, claims = {}, []
    for r in rows:
        new, dropped = parse.only_stated(r["claim"], r["sentence"])
        k = (r["area"], *new.values())
        if k not in memo:
            memo[k] = _verdict((r["area"], new))
        claims.append({"source": f"{r['extract_id']}-k{r['k']}", "area": r["area"], "sentence": r["sentence"], "claim": new,
                       "reader": r["claim"], "dropped": dropped, "new_verdict": memo[k], "old_verdict": r["verdict"]})
    picked = sample(claims)
    rng = random.Random(SEED + 1)
    picked += [p | {"repeat": True} for p in rng.sample(picked, REPEATS)]
    rng.shuffle(picked)
    for i, p in enumerate(picked, 1):
        p["card"] = f"c{i:02d}"
    (OUT / "maps").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        assert all(pool.map(_draw, [(p["card"], p["claim"], p["area"]) for p in picked]))
    (OUT / "key.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in picked), encoding="utf-8")
    cards = [{"id": p["card"], "place": p["claim"]["place"], "area": geo.AREAS[p["area"]]["label"],
              "sentence": p["sentence"], "claim": plain(p["claim"])} for p in picked]
    page = (Path(__file__).parent / "labels.html").read_text(encoding="utf-8")
    data = json.dumps(cards, ensure_ascii=False).replace("</", "<\\/")
    (OUT / "index.html").write_text(page.replace("/*CARDS*/[]", data), encoding="utf-8")
    return OUT / "index.html"


def faithful(claim: dict, lab: dict) -> bool:
    """The reader's claim says something the person also read in the sentence."""
    return lab["relation"] == claim["relation"] and all(claim[f] in lab[f] for f in ("hazard", "scenario", "band"))


def miss(claim: dict, lab: dict) -> str:
    """same, vaguer (the claim leaves open what the person read) or wrong (it says something else)."""
    if faithful(claim, lab):
        return "same"
    said = [f for f in ("hazard", "scenario", "band") if claim[f] != "any"]
    return "vaguer" if lab["relation"] == claim["relation"] and all(claim[f] in lab[f] for f in said) else "wrong"


def score(key: list[dict], labels: dict[str, dict]) -> dict:
    done = [(k, labels[k["card"]]) for k in key if k["card"] in labels]
    first = [(k, v) for k, v in done if not k.get("repeat")]
    taken = Counter(tuple(k["cell"]) for k, _ in first)

    def rate(hit, rows):
        w = [(k["cell_size"] / taken[tuple(k["cell"])], hit(k, v)) for k, v in rows]
        return {"n": len(rows), "plain": sum(h for _, h in w) / len(w) if w else None,
                "weighted": sum(a * h for a, h in w) / sum(a for a, _ in w) if w else None}

    judged = [(k, v) for k, v in first if v.get("map")]
    by_source = {k["source"]: v for k, v in first}
    twice = [(by_source[k["source"]], v) for k, v in done if k.get("repeat") and k["source"] in by_source]
    return {"reader as it was": rate(lambda k, v: faithful(k["reader"], v), first),
            "reader, stated only": rate(lambda k, v: faithful(k["claim"], v), first),
            "stated only, not wrong": rate(lambda k, v: miss(k["claim"], v) != "wrong", first),
            "checker = person": rate(lambda k, v: k["new_verdict"] == v["map"], judged),
            "confusion (checker, person)": {f"{a} / {b}": n for (a, b), n in
                                            Counter((k["new_verdict"], v["map"]) for k, v in judged).items()},
            "same answer twice": [sum(a == b for a, b in twice), len(twice)]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "score"])
    ap.add_argument("file", nargs="?")
    a = ap.parse_args(argv)
    if a.step == "build":
        print(build())
        return 0
    labels = json.loads(Path(a.file).read_text(encoding="utf-8"))
    print(json.dumps(score(parse.read_jsonl(OUT / "key.jsonl"), labels), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
