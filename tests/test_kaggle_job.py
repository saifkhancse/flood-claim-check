import ast
import base64
import gzip
import json
import re

import pytest

from floodcheck import kaggle_job


def _req(tmp_path, rows):
    p = tmp_path / "draft.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def test_build_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_job, "JOBS", tmp_path / "jobs")
    rows = [{"id": f"draft-x-{i}", "stage": "draft", "area": "cork", "prompt_hash": "abc",
             "messages": [{"role": "user", "content": f"hello {i} ünicode"}]} for i in range(3)]
    out = kaggle_job.build(_req(tmp_path, rows), "qwen3-8b")
    code = (out / "job.py").read_text(encoding="utf-8")
    ast.parse(code)
    assert "__" + "PAYLOAD" not in code and "Qwen/Qwen3-8B" in code and '"abc"' in code
    payload = re.search(r"b64decode\('([^']+)'\)", code).group(1)
    back = [json.loads(x) for x in gzip.decompress(base64.b64decode(payload)).decode().splitlines()]
    assert back == [{k: r[k] for k in ("id", "stage", "messages")} for r in rows]
    meta = json.loads((out / "job.json").read_text())
    assert meta["gpu"] and meta["slug"] == "fcc-draft-qwen3-8b"


def test_mixed_prompt_versions_refused(tmp_path):
    rows = [{"id": "a", "stage": "draft", "prompt_hash": "1", "messages": []},
            {"id": "b", "stage": "draft", "prompt_hash": "2", "messages": []}]
    with pytest.raises(ValueError):
        kaggle_job.build(_req(tmp_path, rows), "qwen3-8b")
