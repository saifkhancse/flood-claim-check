"""Prompts for training a drafter against the map checker, split by council.

    python -m floodcheck.rl_data

train  ten councils that share no border with the study areas (geo.RL_AREAS split=train):
       every distinct populated place inside mapped (AFA) coverage gets the C0 prompt and one
       focused variant (present-day or future), and each council gets county-level prompts
       (prompts/rl/draft_county.txt) that ask for actions in different named places
dev    Meath and Kildare, built the same way: training settings are chosen here, never on test
test   sealed: the 54 study targets of Cork County and Dublin City in C0 and C1 (the same
       prompts as the first drafting run plus the claim block), and 24 Limerick towns in C0

Every prompt is the frozen drafting prompt with "and nothing else" dropped and the claim
block instruction (prompts/rl/claims_block.txt) added.
"""
from __future__ import annotations

import json
import random

from . import bench, draft, geo
from .checker import Claim, check

OUT = geo.ROOT / "outputs" / "rl" / "data"
SEED = 2027
N_TRAIN = 40
N_LIMERICK = 24
END = "Write a numbered list and nothing else."


def council_name(area: str) -> str:
    return geo.ALL_AREAS[area]["council"].title().replace(" And ", " and ")


def claims_block() -> str:
    return (draft.PROMPTS / "rl" / "claims_block.txt").read_text(encoding="utf-8").strip()


def with_block(user: str) -> str:
    assert user.rstrip().endswith(END), user[-80:]
    return user.rstrip()[: -len(END)] + "Write a numbered list.\n\n" + claims_block()


def towns(area: str, n: int, seed: int = SEED) -> list[str]:
    """Towns inside mapped coverage, alternating exposed and not exposed (medium band)."""
    rng = random.Random(f"{seed}-{area}-rl")
    rest = [p for p in bench._places(area) if p["coverage"] >= 0.5 and draft._is_town(p, area)]
    exp = {p["name"]: check(Claim(p["name"], "at_risk", band="medium"), area).label == "supported"
           for p in rest}
    pos = sorted(k for k, e in exp.items() if e)
    neg = sorted(k for k, e in exp.items() if not e)
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = []
    while len(out) < n and (pos or neg):
        for pool in (pos, neg):
            if pool and len(out) < n:
                out.append(pool.pop())
    return out


FOCUS = ("present-day flood risk", "flood risk under future climate scenarios")
INLAND = {"kilkenny", "westmeath", "offaly", "kildare"}  # no coastal flood extents


def mapped_places(area: str) -> list[str]:
    """Distinct populated places inside mapped coverage, from the reward table (the flood maps
    cover only a few hundred communities, so this is the ceiling, not a sample)."""
    from . import reward
    t = reward.load_tables([area])[0][area]
    chk = reward.TableChecker(t, frozenset())
    names = {t["places"][k]["name"] for k in chk.populated_keys() if t["places"][k]["covered"]}
    return sorted(names)


def _request(area: str, place: str, split: str, kind: str, template: str, **kw) -> dict:
    sys_msg = draft.prompt("system").format(council=council_name(area))
    user = template.format(place=place, council=council_name(area), **kw)
    tag = geo.norm(place).replace(" ", "_") if place else kind
    return {"id": f"rl-{split}-{area}-{kind}-{tag}", "split": split, "area": area, "place": place,
            "condition": kind, "messages": [{"role": "system", "content": sys_msg},
                                            {"role": "user", "content": with_block(user)}]}


def council_requests(area: str, split: str) -> list[dict]:
    focus_t = (draft.PROMPTS / "rl" / "draft_focus.txt").read_text(encoding="utf-8")
    county_t = (draft.PROMPTS / "rl" / "draft_county.txt").read_text(encoding="utf-8")
    c0_t = draft.prompt("draft_c0")
    out = []
    for i, p in enumerate(mapped_places(area)):
        out.append(_request(area, p, split, "c0", c0_t))
        out.append(_request(area, p, split, "focus", focus_t, focus=FOCUS[i % 2]))
    hazards = ("river",) if area in INLAND else ("river", "coastal")
    for h in hazards:
        for j, f in enumerate(FOCUS):
            out.append(_request(area, "", split, f"county{h}{j}", county_t,
                                focus=f.replace("flood risk", f"{h} flood risk")))
    return out


def c0_request(area: str, place: str, split: str) -> dict:
    sys_msg = draft.prompt("system").format(council=council_name(area))
    user = draft.prompt("draft_c0").format(place=place, council=council_name(area))
    return {"id": f"rl-{split}-{area}-c0-{geo.norm(place).replace(' ', '_')}", "split": split,
            "area": area, "place": place, "condition": "c0",
            "messages": [{"role": "system", "content": sys_msg},
                         {"role": "user", "content": with_block(user)}]}


def study_requests() -> list[dict]:
    """The first run's Cork and Dublin C0/C1 prompts, with the claim block added."""
    rows = [json.loads(x) for x in (draft.OUT / "draft.jsonl").read_text(encoding="utf-8").splitlines()]
    out = []
    for r in rows:
        if r["condition"] not in ("c0", "c1"):
            continue
        msgs = [dict(m) for m in r["messages"]]
        msgs[-1]["content"] = with_block(msgs[-1]["content"])
        out.append({"id": "rl-test-" + r["id"].removeprefix("draft-"), "split": "test", "area": r["area"],
                    "place": r["place"], "condition": r["condition"], "messages": msgs})
    return out


def build() -> dict[str, list[dict]]:
    sets = {"train": [], "dev": [], "test": study_requests()}
    for area, meta in geo.RL_AREAS.items():
        if meta["split"] == "test":  # Limerick zero-shot: same town C0 prompts as before
            sets["test"] += [c0_request(area, p, "test") for p in towns(area, N_LIMERICK)]
        else:
            sets[meta["split"]] += council_requests(area, meta["split"])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)), f"duplicate ids in {name}"
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return sets


def main():
    sets = build()
    for k, v in sets.items():
        by = {}
        for r in v:
            by[(r["area"], r["condition"])] = by.get((r["area"], r["condition"]), 0) + 1
        print(k, len(v), by)


if __name__ == "__main__":
    main()
