"""Draw the report figures from the run files: python -m floodcheck.figures

Writes docs/figures/verdicts.png (first run) and docs/figures/training.png (dev councils only).
No flood extents are drawn here, so the pictures can be shared.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import geo, parse, reward
from .kaggle_rl import MIN_FRAC

OUT = geo.ROOT / "docs" / "figures"
RUNS = geo.ROOT / "outputs" / "rl" / "colab"
BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#c9c9c9", "#191919", "#666666"
VERDICTS = [("supported", BLUE), ("contradicted", ORANGE), ("unverifiable", GREY)]
CONDITIONS = {"c0": "no plan text", "c1": "plan passages", "c2": "plan passages + map facts"}
MODELS = {"qwen3-8b": "Qwen3 8B", "granite-3.3-8b": "Granite 3.3 8B"}
TRAINED = [("fcc-rl-base", "base", "before training"), ("fcc-rl-grpo1", "grpo_1", "trained, seed 1"),
           ("fcc-rl-grpo2", "grpo_2", "trained, seed 2"), ("fcc-rl-grpo3", "grpo_3", "trained, seed 3"),
           ("fcc-rl-grpo1flat", "grpo_1_flat", "plain points")]
SAMPLES = (11, 22, 33)


def _clean(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#dddddd")
    ax.tick_params(length=0, colors=SOFT, labelsize=10)


def verdict_shares(rows: list[dict]) -> dict[tuple[str, str], dict[str, float]]:
    count = defaultdict(Counter)
    for r in rows:
        count[r["draft_model"], r["condition"]][r["verdict"]] += 1
    return {k: {v: c[v] / sum(c.values()) for v, _ in VERDICTS} for k, c in count.items()}


def verdicts() -> None:
    share = verdict_shares(parse.read_jsonl(geo.ROOT / "outputs" / "eval" / "main" / "claims.jsonl"))
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.4), sharex=True)
    for ax, (model, name) in zip(axes, MODELS.items()):
        for y, (cond, _) in enumerate(CONDITIONS.items()):
            left = 0.0
            for v, colour in VERDICTS:
                w = share[model, cond][v]
                ax.barh(y, w, left=left, height=0.58, color=colour, edgecolor="white", linewidth=2)
                ax.text(left + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=10,
                        color=INK if v != "supported" else "white")
                left += w
        ax.set_yticks(range(len(CONDITIONS)), CONDITIONS.values())
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_title(name, loc="left", fontsize=11, color=INK)
        _clean(ax)
        ax.spines["bottom"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in VERDICTS]
    fig.legend(handles, ["backed by the map", "contradicted by the map", "cannot be checked on these maps"],
               loc="lower center", ncol=3, frameon=False, fontsize=10, labelcolor=SOFT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "verdicts.png", dpi=180, facecolor="white")
    plt.close(fig)


def training_rows(boot: int = 2000) -> list[dict]:
    """Per run: drafts with nothing checkable, claims right, a blind guess at the same claims, and the gap."""
    tables, national = reward.load_tables([a for a, m in geo.RL_AREAS.items() if m["split"] == "dev"])
    maps = {a: reward.TableChecker(t, national, MIN_FRAC) for a, t in tables.items()}
    keys = {a: c.populated_keys() for a, c in maps.items()}
    rng, out = random.Random(0), []
    for folder, run, name in TRAINED:
        prompts = {p["id"]: p for p in parse.read_jsonl(RUNS / folder / "rl_job" / "dev.jsonl")}
        by_place, drafts, empty = defaultdict(list), 0, 0
        for g in parse.read_jsonl(RUNS / folder / "runs" / run / "gens_dev.jsonl"):
            if g["sample"] not in SAMPLES:
                continue
            p = prompts[g["id"]]
            c = maps[p["area"]]
            seen = reward.score(g["text"], c, p["place"], reward.R3, keys[p["area"]]).get("verdicts") or []
            checked = [v for v in seen if v["label"] in reward.CHECKED]
            drafts += 1
            empty += not checked
            for v in checked:
                if c.covered(v["place"]):
                    b = c.base_rate(v["hazard"], v["scenario"], covered_only=True)
                    by_place[p["area"], p["place"] or p["id"]].append(
                        (v["label"] == "supported", b if v["relation"] == "at_risk" else 1 - b))

        def gap(places):
            z = [x for k in places for x in by_place[k]]
            return mean(a for a, _ in z) - mean(b for _, b in z)

        places = list(by_place)
        draws = sorted(gap(rng.choices(places, k=len(places))) for _ in range(boot))
        flat = [x for z in by_place.values() for x in z]
        out.append({"run": name, "drafts": drafts, "nothing_checkable": empty / drafts, "claims": len(flat),
                    "right": mean(a for a, _ in flat), "blind": mean(b for _, b in flat), "gap": gap(places),
                    "low": draws[int(0.025 * boot)], "high": draws[int(0.975 * boot) - 1]})
    return out


def training(rows: list[dict], name: str = "training.png") -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    ys = range(len(rows))
    a.barh(ys, [r["nothing_checkable"] for r in rows], height=0.55, color=BLUE)
    for y, r in zip(ys, rows):
        a.text(r["nothing_checkable"] + 0.015, y, f"{r['nothing_checkable']:.0%}", va="center", fontsize=10, color=INK)
    a.set_yticks(ys, [r["run"] for r in rows])
    a.set_xlim(0, 1)
    a.set_xticks([])
    a.set_title("Drafts with nothing to check", loc="left", fontsize=11, color=INK)
    b.axvline(0, color="#999999", linewidth=1)
    for y, r in zip(ys, rows):
        b.plot([100 * r["low"], 100 * r["high"]], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        b.plot(100 * r["gap"], y, "o", color=BLUE, markersize=8, markeredgecolor="white")
    b.set_xlabel("percentage points, 95% range", fontsize=10, color=SOFT)
    b.set_title("Claims right, compared with a blind guess", loc="left", fontsize=11, color=INK)
    a.invert_yaxis()
    for ax in (a, b):
        _clean(ax)
    a.spines["bottom"].set_visible(False)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / name, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    verdicts()
    rows = training_rows()
    training(rows)
    for r in rows:
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
