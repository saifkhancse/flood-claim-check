"""Climate action plan text: page-cited chunks and BM25 retrieval.

Each council plan is split into overlapping word windows that never cross a page, so every
retrieved passage carries exactly one page number for citation checks.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache

import pymupdf
from rank_bm25 import BM25Okapi

from . import geo

PLAN_FILES = {
    "cork": "plans/cork-county-council-climate-action-plan-2024-2029.pdf",
    "dublin": "plans/final-cap-2024-2029.pdf",
}
WINDOW, STRIDE = 120, 80  # words
_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("""a an and are as at be by for from has have in into is it its of on or that the
their there these this to was were will with which within our we us""".split())


@dataclass
class Chunk:
    id: str
    area: str
    page: int  # 1-based, as printed by a PDF viewer
    text: str


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


def _clean(text: str) -> str:
    text = text.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=None)
def chunks(area: str) -> list[Chunk]:
    cache = geo.INTERIM / area / "plan_chunks.jsonl"
    if cache.exists():
        return [Chunk(**json.loads(line)) for line in cache.open(encoding="utf-8")]
    out = []
    with pymupdf.open(geo.RAW / PLAN_FILES[area]) as doc:
        for pno, page in enumerate(doc, start=1):
            words = _clean(page.get_text()).split()
            if len(words) < 15:
                continue  # cover pages, full-page figures
            for start in range(0, max(1, len(words) - WINDOW + STRIDE), STRIDE):
                piece = " ".join(words[start:start + WINDOW])
                out.append(Chunk(f"{area}-p{pno}-{start}", area, pno, piece))
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return out


@lru_cache(maxsize=None)
def _index(area: str) -> BM25Okapi:
    return BM25Okapi([tokens(c.text) for c in chunks(area)])


def search(area: str, query: str, k: int = 5, must: str | None = None) -> list[tuple[Chunk, float]]:
    """Top-k chunks by BM25. With `must`, only chunks containing that phrase are kept."""
    cs = chunks(area)
    scores = _index(area).get_scores(tokens(query))
    order = sorted(range(len(cs)), key=lambda i: -scores[i])
    out = []
    for i in order:
        if scores[i] <= 0:
            break
        if must and must.lower() not in cs[i].text.lower():
            continue
        out.append((cs[i], float(scores[i])))
        if len(out) == k:
            break
    return out


def place_mentions(area: str) -> dict[str, list[int]]:
    """Gazetteer places named in the plan text -> pages, for choosing drafting targets."""
    text_by_page: dict[int, str] = {}
    for c in chunks(area):
        text_by_page.setdefault(c.page, "")
        text_by_page[c.page] += " " + c.text
    found: dict[str, set[int]] = {}
    for name in set(geo.gazetteer(area).name):
        if len(name) < 4:
            continue
        pat = re.compile(rf"\b{re.escape(name)}\b")
        for page, text in text_by_page.items():
            if pat.search(text):
                found.setdefault(name, set()).add(page)
    return {k: sorted(v) for k, v in sorted(found.items(), key=lambda kv: -len(kv[1]))}
