"""Read model outputs back: drafts, extracted claims, self-check labels.

Everything is joined to its request by id, and every repair is recorded, so the
evaluation can report how many outputs needed one and how many were unusable.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

from .checker import Claim, check
from .features import check_sentence

LABELS = ("supported", "contradicted", "unverifiable")

SYNONYMS = {
    "hazard": {"fluvial": "river", "rivers": "river", "tidal": "coastal", "sea": "coastal",
               "surface water": "pluvial", "surface_water": "pluvial", "rainfall": "pluvial",
               "flood": "any", "flooding": "any", "": "any", "unknown": "any"},
    "scenario": {"present": "current", "present day": "current", "present-day": "current",
                 "today": "current", "mid-range": "mrfs", "mid range": "mrfs", "high-end": "hefs",
                 "high end": "hefs", "future": "any", "": "any", "unknown": "any"},
    "band": {"10%": "high", "1%": "medium", "0.5%": "medium", "0.1%": "low", "": "any",
             "unknown": "any"},
    "relation": {"at risk": "at_risk", "exposed": "at_risk", "not at risk": "not_at_risk",
                 "not_exposed": "not_at_risk", "not exposed": "not_at_risk"},
}


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def loads_json(text: str) -> tuple[object | None, str]:
    """Parse a model's JSON answer. Returns (value, how): how is "clean", "repaired" or "failed"."""
    t = text.strip()
    try:
        return json.loads(t), "clean"
    except json.JSONDecodeError:
        pass
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    start = t.find("{")
    if start < 0:
        return None, "failed"
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(t[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(t[start:i + 1]), "repaired"
                except json.JSONDecodeError:
                    return None, "failed"
    return None, "failed"


def _field(name: str, value) -> str:
    v = str(value or "").strip().lower()
    return SYNONYMS.get(name, {}).get(v, v)


def _squash(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def to_claim(raw: dict) -> tuple[Claim | None, str | None]:
    try:
        return Claim(str(raw.get("place", "")).strip(), _field("relation", raw.get("relation")),
                     _field("hazard", raw.get("hazard")), _field("scenario", raw.get("scenario")),
                     _field("band", raw.get("band"))), None
    except (ValueError, TypeError) as e:
        return None, str(e)


# words that have to be in the sentence before a claim may carry the value
CUES = {
    "hazard": {"river": r"river|fluvial|stream|watercourse", "coastal": r"coast|\bsea\b|sea-?level|tidal|tide|surge|estuar|harbour",
               "pluvial": r"pluvial|surface water|rainfall|heavy rain|storm ?water|cloudburst", "groundwater": r"ground ?water|turlough"},
    "scenario": {"current": r"present|current|today|existing|already|\bnow\b", "mrfs": r"mid-? ?range|moderate|mrfs",
                 "hefs": r"high-? ?end|hefs"},
    "band": {"high": r"\b10 ?%|1 in 10\b|frequent", "medium": r"(?<![\d.])1 ?%|0\.5 ?%|1 in 100\b|1 in 200\b",
             "low": r"0\.1 ?%|1 in 1,?000\b"},
}


def only_stated(raw: dict, sentence: str) -> tuple[dict, list[str]]:
    """Drop what the reader added on its own: a hazard, scenario or band with no words for it in
    the sentence becomes "any". Returns the claim and the names of the fields that changed."""
    out, dropped = dict(raw), []
    for name, cues in CUES.items():
        v = _field(name, raw.get(name))
        if v in cues and not re.search(cues[v], sentence, re.I):
            out[name] = "any"
            dropped.append(name)
    return out, dropped


def join(requests: Path, results: Path) -> list[dict]:
    """One row per generation: the request's metadata plus the output."""
    req = {r["id"]: r for r in read_jsonl(requests)}
    out = []
    for g in read_jsonl(results):
        r = req[g["id"]]
        out.append({k: v for k, v in r.items() if k not in ("messages", "prompt_hash")} | g)
    return out


def claims(extract_rows: list[dict], drafts_by_id: dict[str, str], stated_only: bool = False) -> list[dict]:
    """extract_rows: joined extraction generations; drafts_by_id: extraction id -> draft text.
    stated_only: pass every claim through only_stated (off for the first run, which is frozen).
    Returns one row per extracted claim with the checker's verdict attached."""
    out = []
    for row in extract_rows:
        value, how = loads_json(row["text"])
        items = value.get("claims") if isinstance(value, dict) else None
        if not isinstance(items, list):
            out.append({"extract_id": row["id"], "status": "parse_failed", "json": how,
                        "retried": row.get("retried", False)})
            continue
        draft = _squash(drafts_by_id.get(row["id"], ""))
        for k, raw in enumerate(items):
            base = {"extract_id": row["id"], "k": k, "area": row["area"], "target": row["place"],
                    "condition": row["condition"], "draft_model": row.get("draft_model"),
                    "sentence": raw.get("sentence", "") if isinstance(raw, dict) else "", "json": how,
                    "retried": row.get("retried", False)}
            if stated_only and isinstance(raw, dict):
                raw, base["not_stated"] = only_stated(raw, base["sentence"])
            claim, err = to_claim(raw) if isinstance(raw, dict) else (None, "not an object")
            if claim is None:
                out.append(base | {"status": "invalid_claim", "error": err})
                continue
            grounded = bool(base["sentence"]) and _squash(base["sentence"]) in draft
            v = check(claim, row["area"])
            named = [f.to_dict() for f in check_sentence(base["sentence"], claim.place, row["area"])]
            out.append(base | {"status": "ok", "grounded": grounded, "claim": asdict(claim),
                               "verdict": v.label, "reason": v.reason, "evidence": v.to_dict(),
                               "features": named})
    return out


def selfcheck_labels(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        value, how = loads_json(row["text"])
        label = str(value.get("label", "")).strip().lower() if isinstance(value, dict) else ""
        if label not in LABELS:  # free text answer: take the single label word it names
            named = [lab for lab in LABELS if lab in row["text"].lower()]
            label, how = (named[0], "label_from_text") if len(named) == 1 else ("", "failed")
        out.append({"id": row["id"], "item": row.get("item"), "label": label or None, "json": how})
    return out


CITE = re.compile(r"\[p\.?\s*(\d+)\]")


def cited_pages(text: str) -> list[int]:
    return [int(m) for m in CITE.findall(text)]
