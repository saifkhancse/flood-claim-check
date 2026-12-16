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

from . import bench, evaluate, geo, parse
from .checker import Claim, check

RUNS = geo.ROOT / "outputs" / "runs"
REQ = geo.ROOT / "outputs" / "requests"
EVAL = geo.ROOT / "outputs" / "eval"


def _meta(run: str) -> dict:
    return json.loads((RUNS / run / "run_meta.json").read_text(encoding="utf-8"))


def bench_items() -> list[dict]:
    return [json.loads(line) for a in geo.AREAS
            for line in (bench.OUT / f"{a}.jsonl").open(encoding="utf-8")]


def checker_predictions(items: list[dict]) -> dict[str, str]:
    return {it["id"]: check(Claim(it["place"], it["relation"], it["hazard"], it["scenario"],
                                  it["band"]), it["area"]).label for it in items}


def selfcheck_predictions(run: str, requests: str = "selfcheck_bench") -> dict[str, dict[str, str | None]]:
    rows = parse.join(REQ / f"{requests}.jsonl", RUNS / run / "results.jsonl")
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
        d["extract_id"] = d["id"].replace("draft-", "extract-", 1) + f"-{model}-s{d['sample']}"
        d["cited"] = parse.cited_pages(d["text"])
        d["shown"] = d.get("shown_pages") or []
        by_extract[d["extract_id"]] = d
    rows = parse.join(REQ / f"extract-{draft_run}.jsonl", RUNS / extract_run / "results.jsonl")
    claims = parse.claims(rows, {k: d["text"] for k, d in by_extract.items()})
    for d in drafts:
        d["claims"] = []
    for c in claims:
        by_extract[c["extract_id"]]["claims"].append(c)
    return drafts, claims


def _fmt(ci) -> str:
    if isinstance(ci, (list, tuple)):
        p, lo, hi = ci
        return "n/a" if math.isnan(p) else f"{p:.3f} [{lo:.3f}, {hi:.3f}]"
    return str(ci)


def summary(bench_scores: dict | None, draft_scores: dict | None) -> str:
    out = []
    if bench_scores:
        out += ["## Benchmark", "", "| system | n | abstain | accuracy | macro-F1 |", "|---|---|---|---|---|"]
        for name, s in bench_scores["overall"].items():
            out.append(f"| {name} | {s['n']} | {s['abstain']} | {_fmt(s['accuracy'])} | {_fmt(s['macro_f1'])} |")
        if "checker" in bench_scores["overall"]:
            out += ["", "The checker row is a consistency check: gold labels come from the same maps."]
        out += ["", "| pair | only first right | only second right | McNemar p |", "|---|---|---|---|"]
        for pair, r in bench_scores["paired"].items():
            out.append(f"| {pair} | {r['only_a']} | {r['only_b']} | {r['p']:.2g} |")
        out += ["", "| area | " + " | ".join(bench_scores["overall"]) + " |",
                "|---|" + "---|" * len(bench_scores["overall"])]
        for area, g in bench_scores["groups"]["area"].items():
            out.append(f"| {area} | " + " | ".join(f"{v['accuracy']:.3f}" for v in g.values()) + " |")
        out.append("")
    if draft_scores:
        keys = ["drafts", "claims_per_draft", "grounded", "supported", "contradicted", "unverifiable",
                "named_features", "feature_far", "feature_unknown", "supported_but_wrong_feature",
                "drafts_with_citations", "citation_precision", "parse_failed", "invalid_claims"]
        conds = list(draft_scores)
        out += ["## Drafted claims", "", "| | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for k in keys:
            out.append(f"| {k} | " + " | ".join(_fmt(draft_scores[c][k]) for c in conds) + " |")
        out.append("")
    return "\n".join(out)


def _jsonable(x):
    if isinstance(x, float) and math.isnan(x):
        return None
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draft", help="drafting run, e.g. draft-qwen3-8b")
    ap.add_argument("--extract", help="extraction run over that drafting run")
    ap.add_argument("--selfcheck", help="self-check run over the benchmark")
    ap.add_argument("--name", default="main")
    args = ap.parse_args(argv)
    out = EVAL / args.name
    out.mkdir(parents=True, exist_ok=True)
    bench_scores = draft_scores = None
    if args.selfcheck:
        items = bench_items()
        systems = {"checker": checker_predictions(items)} | selfcheck_predictions(args.selfcheck)
        bench_scores = evaluate.bench_eval(items, systems)
        (out / "bench.json").write_text(json.dumps(_jsonable(bench_scores), indent=1), encoding="utf-8")
    if args.draft and args.extract:
        drafts, claims = drafted(args.draft, args.extract)
        draft_scores = evaluate.draft_eval(drafts)
        with (out / "claims.jsonl").open("w", encoding="utf-8") as f:
            for c in claims:
                f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")
        (out / "drafts.json").write_text(json.dumps(_jsonable(draft_scores), indent=1), encoding="utf-8")
    text = summary(bench_scores, draft_scores)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
