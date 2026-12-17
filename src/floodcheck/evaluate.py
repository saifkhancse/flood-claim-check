"""Scores, confidence intervals and paired tests for the benchmark and the drafted claims.

Everything here works on plain rows (dicts), so it can be tested without data or GPUs.

Benchmark: each system (map checker, self-check without plan text, self-check with plan
passages) gives one label per item; scored against the map-derived gold label.
Drafts: claims extracted from each draft, with map verdicts and named-river labels; scored
per prompting condition. Intervals resample the natural unit: benchmark items, or whole
drafts for claim-level rates (claims from one draft are not independent).
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Callable, Iterable

LABELS = ("supported", "contradicted", "unverifiable")
SEED = 2027
N_BOOT = 2000


# ---------------------------------------------------------------- generic statistics

def bootstrap_ci(units: list, stat: Callable[[list], float], n: int = N_BOOT,
                 seed: int = SEED, alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and percentile interval of stat over resampled units."""
    point = stat(units)
    if not units:
        return point, math.nan, math.nan
    rng = random.Random(seed)
    k = len(units)
    vals = sorted(v for v in (stat([units[rng.randrange(k)] for _ in range(k)]) for _ in range(n))
                  if not math.isnan(v))
    if not vals:
        return point, math.nan, math.nan
    lo = vals[int(alpha / 2 * (len(vals) - 1))]
    hi = vals[int((1 - alpha / 2) * (len(vals) - 1))]
    return point, lo, hi


def mcnemar_exact(a_right: list[bool], b_right: list[bool]) -> dict:
    """Two-sided exact McNemar test on paired correctness of systems A and B."""
    if len(a_right) != len(b_right):
        raise ValueError("paired lists differ in length")
    b = sum(1 for x, y in zip(a_right, b_right) if x and not y)  # only A right
    c = sum(1 for x, y in zip(a_right, b_right) if y and not x)  # only B right
    n = b + c
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p": 1.0}
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return {"only_a": b, "only_b": c, "p": min(1.0, 2 * tail)}


# ---------------------------------------------------------------- label metrics

def _prf(gold: list[str], pred: list[str | None], label: str) -> tuple[float, float, float]:
    tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
    fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
    fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
    prec = tp / (tp + fp) if tp + fp else math.nan
    rec = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else (0.0 if tp + fp + fn else math.nan)
    return prec, rec, f1


def macro_f1(pairs: list[tuple[str, str | None]]) -> float:
    gold = [g for g, _ in pairs]
    pred = [p for _, p in pairs]
    f1s = [_prf(gold, pred, lab)[2] for lab in LABELS if lab in gold]
    f1s = [f for f in f1s if not math.isnan(f)]
    return sum(f1s) / len(f1s) if f1s else math.nan


def accuracy(pairs: list[tuple[str, str | None]]) -> float:
    return sum(g == p for g, p in pairs) / len(pairs) if pairs else math.nan


def label_scores(gold: list[str], pred: list[str | None]) -> dict:
    pairs = list(zip(gold, pred))
    out = {"n": len(pairs), "abstain": sum(p is None for p in pred),
           "accuracy": bootstrap_ci(pairs, accuracy), "macro_f1": bootstrap_ci(pairs, macro_f1),
           "per_label": {}, "confusion": {}}
    for lab in LABELS:
        p, r, f = _prf(gold, pred, lab)
        out["per_label"][lab] = {"precision": p, "recall": r, "f1": f, "support": gold.count(lab)}
    conf = Counter((g, p if p is not None else "none") for g, p in pairs)
    out["confusion"] = {f"{g}->{p}": c for (g, p), c in sorted(conf.items())}
    return out


# ---------------------------------------------------------------- benchmark

def bench_eval(items: list[dict], systems: dict[str, dict[str, str | None]],
               by: Iterable[str] = ("area", "kind")) -> dict:
    """items: benchmark rows with id, gold and grouping fields.
    systems: name -> {item id: predicted label or None}. Items a system never answered count as
    abstentions, so every system is scored on the same items."""
    out = {"overall": {}, "groups": {}, "paired": {}}
    gold = [it["gold"] for it in items]
    preds = {name: [s.get(it["id"]) for it in items] for name, s in systems.items()}
    for name, pred in preds.items():
        out["overall"][name] = label_scores(gold, pred)
    for field in by:
        groups = defaultdict(list)
        for i, it in enumerate(items):
            groups[it.get(field)].append(i)
        out["groups"][field] = {
            str(g): {name: {"n": len(idx),
                            "accuracy": accuracy([(gold[i], preds[name][i]) for i in idx])}
                     for name in preds}
            for g, idx in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    names = list(preds)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out["paired"][f"{a} vs {b}"] = mcnemar_exact(
                [g == p for g, p in zip(gold, preds[a])], [g == p for g, p in zip(gold, preds[b])])
    return out


# ---------------------------------------------------------------- drafted claims

def citation_precision(cited: list[int], shown: list[int]) -> float:
    """Share of page citations in a draft that point at a page the model was actually shown."""
    return sum(p in set(shown) for p in cited) / len(cited) if cited else math.nan


def _rate(drafts: list[dict], num: Callable[[dict], int], den: Callable[[dict], int]) -> float:
    d = sum(den(x) for x in drafts)
    return sum(num(x) for x in drafts) / d if d else math.nan


def draft_eval(drafts: list[dict]) -> dict:
    """drafts: one row per generated draft with condition, cited, shown and claims, where claims
    are parse.claims rows for that draft. Rates pool claims within a condition; intervals
    resample drafts."""
    out = {}
    by_cond = defaultdict(list)
    for d in drafts:
        by_cond[d["condition"]].append(d)
    for cond, ds in sorted(by_cond.items()):
        ok = lambda d: [c for c in d["claims"] if c.get("status") == "ok"]  # noqa: E731
        feats = lambda d: [f for c in ok(d) for f in c.get("features", [])]  # noqa: E731
        res = {"drafts": len(ds),
               "claims_per_draft": bootstrap_ci(ds, lambda xs: sum(len(ok(d)) for d in xs) / len(xs)),
               "parse_failed": sum(1 for d in ds for c in d["claims"] if c.get("status") == "parse_failed"),
               "invalid_claims": sum(1 for d in ds for c in d["claims"] if c.get("status") == "invalid_claim"),
               "grounded": bootstrap_ci(ds, lambda xs: _rate(
                   xs, lambda d: sum(c["grounded"] for c in ok(d)), lambda d: len(ok(d))))}
        for lab in LABELS:
            res[lab] = bootstrap_ci(ds, lambda xs, lab=lab: _rate(
                xs, lambda d: sum(c["verdict"] == lab for c in ok(d)), lambda d: len(ok(d))))
        res["reasons"] = dict(Counter(c.get("reason") for d in ds for c in ok(d)).most_common())
        res["named_features"] = sum(len(feats(d)) for d in ds)
        for lab in ("far", "unknown"):
            res[f"feature_{lab}"] = bootstrap_ci(ds, lambda xs, lab=lab: _rate(
                xs, lambda d: sum(f["label"] == lab for f in feats(d)), lambda d: len(feats(d))))
        efeats = lambda d: [f for f in feats(d) if f.get("epa_label")]  # noqa: E731
        res["features_with_epa"] = sum(len(efeats(d)) for d in ds)
        if res["features_with_epa"]:
            res["feature_far_epa"] = bootstrap_ci(ds, lambda xs: _rate(
                xs, lambda d: sum(f["epa_label"] == "far" for f in efeats(d)), lambda d: len(efeats(d))))
            res["osm_epa_agree"] = bootstrap_ci(ds, lambda xs: _rate(
                xs, lambda d: sum(f["epa_label"] == f["label"] for f in efeats(d)), lambda d: len(efeats(d))))
        res["supported_but_wrong_feature"] = sum(
            1 for d in ds for c in ok(d)
            if c["verdict"] == "supported" and any(f["label"] != "near" for f in c.get("features", [])))
        cited = [d for d in ds if d.get("cited")]
        res["drafts_with_citations"] = len(cited)
        res["citation_precision"] = bootstrap_ci(cited, lambda xs: _rate(
            xs, lambda d: sum(p in set(d["shown"]) for p in d["cited"]), lambda d: len(d["cited"])))
        out[cond] = res
    return out


def transfer_gap(bench: dict, system: str, source: str = "cork", target: str = "dublin") -> float:
    """Accuracy drop from the development area to the transfer area for one system."""
    g = bench["groups"]["area"]
    return g[source][system]["accuracy"] - g[target][system]["accuracy"]
