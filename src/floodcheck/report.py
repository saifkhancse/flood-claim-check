"""Turn finished runs into scores: python -m floodcheck.report --draft draft-qwen3-8b ...

Reads outputs/runs/<run>/results.jsonl with the request file each run was built from, and
writes outputs/eval/<name>/ with the per-claim rows, the score dictionaries and a short
markdown summary. Nothing here calls a model.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from . import bench, draft, evaluate, geo, parse
from .checker import Claim, check

RUNS = geo.ROOT / "outputs" / "runs"
REQ = geo.ROOT / "outputs" / "requests"
EVAL = geo.ROOT / "outputs" / "eval"


def _meta(run: str) -> dict:
    return json.loads((RUNS / run / "run_meta.json").read_text(encoding="utf-8"))


def _with_retry(rows: list[dict], requests: str, run: str) -> list[dict]:
    """Swap in outputs from the retry run of cut-off generations (same prompt, larger cap),
    if one exists: outputs/runs/<requests>-retry-<model>. Rows keep a "retried" flag."""
    retry = RUNS / f"{requests}-retry-{_meta(run)['model']}"
    if not (retry / "results.jsonl").exists():
        return rows
    new = {r["id"]: r for r in parse.join(REQ / f"{requests}-retry.jsonl", retry / "results.jsonl")}
    return [(new[r["id"]] | {"retried": True}) if r["id"] in new else r for r in rows]


def bench_items() -> list[dict]:
    return [json.loads(line) for a in geo.AREAS
            for line in (bench.OUT / f"{a}.jsonl").open(encoding="utf-8")]


def checker_predictions(items: list[dict], mode: str = "footprint") -> dict[str, str]:
    return {it["id"]: check(Claim(it["place"], it["relation"], it["hazard"], it["scenario"],
                                  it["band"]), it["area"], mode=mode).label for it in items}


def selfcheck_predictions(run: str, requests: str = "selfcheck_bench") -> dict[str, dict[str, str | None]]:
    rows = _with_retry(parse.join(REQ / f"{requests}.jsonl", RUNS / run / "results.jsonl"), requests, run)
    stage = {r["id"]: r["stage"] for r in rows}
    out = defaultdict(dict)
    for lab in parse.selfcheck_labels(rows):
        out[stage[lab["id"]].replace("selfcheck_", "")][lab["item"]] = lab["label"]
    return dict(out)


def drafted(draft_run: str, extract_run: str) -> tuple[list[dict], list[dict]]:
    """Drafts with their claims attached, and the flat claim rows."""
    model = _meta(draft_run)["model"]
    drafts = parse.join(REQ / "draft.jsonl", RUNS / draft_run / "results.jsonl")
    by_extract = {}
    for d in drafts:
        d["model"] = model
        d["extract_id"] = d["id"].replace("draft-", "extract-", 1) + f"-{model}-s{d['sample']}"
        d["cited"] = parse.cited_pages(d["text"])
        d["shown"] = d.get("shown_pages") or []
        by_extract[d["extract_id"]] = d
    req = f"extract-{draft_run}"
    rows = _with_retry(parse.join(REQ / f"{req}.jsonl", RUNS / extract_run / "results.jsonl"), req, extract_run)
    claims = parse.claims(rows, {k: d["text"] for k, d in by_extract.items()})
    for d in drafts:
        d["claims"] = []
    for c in claims:
        by_extract[c["extract_id"]]["claims"].append(c)
    return drafts, claims


def ok_claims(claims: list[dict]) -> list[dict]:
    """Checked claims as scoring items: the map verdict is the reference label."""
    return [{"id": draft.claim_id(c), "gold": c["verdict"], "area": c["area"], "condition": c["condition"],
             "model": c["draft_model"], "c": c} for c in claims if c.get("status") == "ok"]


def drafted_selfcheck(run: str, name: str, items: list[dict]) -> dict:
    """S0/S1 on the drafts' own claims, scored against the map verdict for the same claim."""
    systems = selfcheck_predictions(run, f"selfcheck_drafts-{name}")
    return evaluate.bench_eval(items, systems, by=("area", "condition", "model"))


def point_ablation(items: list[dict]) -> dict:
    """The same drafted claims checked with the place as a single point instead of its
    footprint: agreement with the footprint verdict, per condition."""
    pred = {}
    for it in items:
        c = it["c"]["claim"]
        pred[it["id"]] = check(Claim(c["place"], c["relation"], c["hazard"], c["scenario"], c["band"]),
                               it["area"], mode="point").label
    return evaluate.bench_eval(items, {"point": pred}, by=("area", "condition"))


def _fmt(ci) -> str:
    if isinstance(ci, (list, tuple)):
        p, lo, hi = ci
        return "n/a" if math.isnan(p) else f"{p:.3f} [{lo:.3f}, {hi:.3f}]"
    return str(ci)


def _bench_table(scores: dict, title: str, note: str = "") -> list[str]:
    out = [f"## {title}", "", "| system | n | abstain | accuracy | macro-F1 |", "|---|---|---|---|---|"]
    for name, s in scores["overall"].items():
        out.append(f"| {name} | {s['n']} | {s['abstain']} | {_fmt(s['accuracy'])} | {_fmt(s['macro_f1'])} |")
    if note:
        out += ["", note]
    if scores["paired"]:
        out += ["", "| pair | only first right | only second right | McNemar p |", "|---|---|---|---|"]
        for pair, r in scores["paired"].items():
            out.append(f"| {pair} | {r['only_a']} | {r['only_b']} | {r['p']:.2g} |")
    names = list(scores["overall"])
    for field, groups in scores["groups"].items():
        out += ["", f"| {field} | n | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for g, v in groups.items():
            n = next(iter(v.values()))["n"]
            out.append(f"| {g} | {n} | " + " | ".join(f"{v[k]['accuracy']:.3f}" for k in names) + " |")
    return out + [""]


DRAFT_KEYS = ["drafts", "claims_per_draft", "grounded", "supported", "contradicted", "unverifiable",
              "named_features", "feature_far", "feature_unknown", "features_with_epa", "feature_far_epa",
              "osm_epa_agree", "supported_but_wrong_feature", "drafts_with_citations",
              "citation_precision", "parse_failed", "invalid_claims"]


def summary(bench_scores: dict | None, draft_scores: dict | None, selfcheck_drafts: dict | None = None,
            ablation: dict | None = None, retried: int = 0) -> str:
    out = []
    if bench_scores:
        note = ("The checker row is a consistency check: gold labels come from the same maps."
                if "checker" in bench_scores["overall"] else "")
        if "checker_point" in bench_scores["overall"]:
            note += " checker_point locates each place by a single point instead of its footprint."
        out += _bench_table(bench_scores, "Benchmark", note.strip())
    for model, scores in (draft_scores or {}).items():
        conds = list(scores)
        out += [f"## Drafted claims, {model}", "", "| | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for k in DRAFT_KEYS:
            if any(k in scores[c] for c in conds):
                out.append(f"| {k} | " + " | ".join(_fmt(scores[c].get(k, "")) for c in conds) + " |")
        out.append("")
    if retried:
        out += [f"{retried} generations hit the output cap and were run again with a larger cap.", ""]
    if selfcheck_drafts:
        out += _bench_table(selfcheck_drafts, "Self-verification on drafted claims",
                            "Reference label: the map verdict for the same claim.")
    if ablation:
        out += _bench_table(ablation, "Point instead of footprint, drafted claims",
                            "Accuracy here is agreement with the footprint verdict.")
    return "\n".join(out)


def _jsonable(x):
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draft", nargs="*", default=[], help="drafting runs, e.g. draft-qwen3-8b")
    ap.add_argument("--extract", nargs="*", default=[], help="the extraction run over each drafting run")
    ap.add_argument("--selfcheck", help="self-check run over the benchmark")
    ap.add_argument("--selfcheck-drafts", help="self-check run over this eval's drafted claims")
    ap.add_argument("--ablation", action="store_true", help="also check places as points")
    ap.add_argument("--name", default="main")
    args = ap.parse_args(argv)
    if len(args.draft) != len(args.extract):
        ap.error("give one --extract run per --draft run")
    out = EVAL / args.name
    out.mkdir(parents=True, exist_ok=True)
    bench_scores = selfcheck_scores = ablation = None
    draft_scores, claims = {}, []
    if args.selfcheck:
        items = bench_items()
        systems = {"checker": checker_predictions(items)}
        if args.ablation:
            systems["checker_point"] = checker_predictions(items, mode="point")
        systems |= selfcheck_predictions(args.selfcheck)
        bench_scores = evaluate.bench_eval(items, systems)
        _dump(out / "bench.json", bench_scores)
    retried = 0
    for d_run, e_run in zip(args.draft, args.extract):
        drafts, cl = drafted(d_run, e_run)
        draft_scores[_meta(d_run)["model"]] = evaluate.draft_eval(drafts)
        claims += cl
        retried += len({c["extract_id"] for c in cl if c.get("retried")})
    if claims:
        with (out / "claims.jsonl").open("w", encoding="utf-8") as f:
            for c in claims:
                f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")
        _dump(out / "drafts.json", draft_scores)
        items = ok_claims(claims)
        if args.selfcheck_drafts:
            selfcheck_scores = drafted_selfcheck(args.selfcheck_drafts, args.name, items)
            _dump(out / "selfcheck_drafts.json", selfcheck_scores)
        if args.ablation:
            ablation = point_ablation(items)
            _dump(out / "ablation_point.json", ablation)
    text = summary(bench_scores, draft_scores, selfcheck_scores, ablation, retried)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
