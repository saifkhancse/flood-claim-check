"""Turn a request file into a self-contained Kaggle GPU job (vLLM, open-weight model).

    python -m floodcheck.kaggle_job outputs/requests/draft.jsonl --model qwen3-8b

writes outputs/kaggle_jobs/<stage>-<model>/{job.py, job.json}. The requests travel inside
job.py (gzip + base64), so the job needs no dataset upload. Outputs written on Kaggle:
results.jsonl (id, sample, text, finish_reason, token counts) and run_meta.json.

Sampling: drafts take 3 samples with fixed seeds at the model card's non-thinking settings,
so every condition is compared over the same seeds. Extraction and self-checks are greedy.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

from . import geo

JOBS = geo.ROOT / "outputs" / "kaggle_jobs"

MODELS = {
    # name: (hub id, vllm kwargs). T4 has no bf16, so fp16; two T4s -> tensor parallel 2.
    "qwen3-8b": ("Qwen/Qwen3-8B", {"dtype": "half", "tensor_parallel_size": 2, "max_model_len": 8192}),
    "qwen3-14b-awq": ("Qwen/Qwen3-14B-AWQ", {"dtype": "half", "quantization": "awq",
                                             "tensor_parallel_size": 2, "max_model_len": 8192}),
    # second drafting family, Apache 2.0, not gated on the hub
    "granite-3.3-8b": ("ibm-granite/granite-3.3-8b-instruct", {"dtype": "half", "tensor_parallel_size": 2,
                                                              "max_model_len": 8192}),
}
DRAFT_SEEDS = (11, 22, 33)
DRAFT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 900}
GREEDY = {"temperature": 0.0, "max_tokens": 700}
SMOKE_N = 8

TEMPLATE = r'''# %% [markdown]
# # flood-claim-check: __STAGE__ with __MODEL__
# Runs the embedded requests through vLLM and writes results.jsonl + run_meta.json.

# %%
import os, subprocess, sys, time
SMOKE = os.environ.get("SMOKE") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
t0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm==__VLLM__"], check=True)
print("pip done in", round(time.time() - t0), "s", flush=True)

# %%
import base64, gzip, json
from importlib.metadata import version
REQ = [json.loads(l) for l in gzip.decompress(base64.b64decode(__PAYLOAD__)).decode("utf-8").splitlines()]
if SMOKE:
    REQ = REQ[:__SMOKE_N__]
print(len(REQ), "requests, smoke =", SMOKE, flush=True)

# %%
from vllm import LLM, SamplingParams
llm = LLM(model="__HUB__", seed=0, enforce_eager=False, gpu_memory_utilization=0.90, **__VLLM_KW__)
tok = llm.get_tokenizer()

def render(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

prompts, keys, params = [], [], []
for r in REQ:
    text = render(r["messages"])
    if r["stage"] == "draft":
        for s in __SEEDS__:
            prompts.append(text); keys.append((r["id"], s))
            params.append(SamplingParams(seed=s, **__DRAFT__))
    else:
        prompts.append(text); keys.append((r["id"], 0))
        params.append(SamplingParams(**__GREEDY__))
t1 = time.time()
outs = llm.generate(prompts, params)
gen_s = time.time() - t1

# %%
n_in = n_out = 0
with open(os.path.join(OUT, "results.jsonl"), "w", encoding="utf-8") as f:
    for (rid, s), o in zip(keys, outs):
        c = o.outputs[0]
        n_in += len(o.prompt_token_ids); n_out += len(c.token_ids)
        f.write(json.dumps({"id": rid, "sample": s, "text": c.text, "finish_reason": c.finish_reason,
                            "prompt_tokens": len(o.prompt_token_ids), "output_tokens": len(c.token_ids)},
                           ensure_ascii=False) + "\n")
meta = {"stage": "__STAGE__", "model": "__MODEL__", "hub": "__HUB__", "vllm": version("vllm"),
        "smoke": SMOKE, "requests": len(REQ), "generations": len(outs), "prompt_hash": "__PHASH__",
        "draft_sampling": __DRAFT__, "seeds": list(__SEEDS__), "greedy": __GREEDY__,
        "generate_seconds": round(gen_s, 1), "prompt_tokens": n_in, "output_tokens": n_out,
        "total_seconds": round(time.time() - t0, 1)}
json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=1)
print(json.dumps(meta), flush=True)
'''

VLLM_VERSION = "0.35.0"  # Kaggle image is Python 3.13 (Dec 2026); 0.10.x needs <3.13


def build(requests: Path, model: str, max_tokens: int | None = None) -> Path:
    rows = [json.loads(line) for line in requests.open(encoding="utf-8")]
    stages = {r["stage"].split("_")[0] for r in rows}
    stage = requests.stem
    hashes = {r["prompt_hash"] for r in rows}
    if len(hashes) != 1:
        raise ValueError(f"mixed prompt versions in {requests}: {hashes}")
    hub, kw = MODELS[model]
    greedy = GREEDY | ({"max_tokens": max_tokens} if max_tokens else {})
    payload = base64.b64encode(gzip.compress("\n".join(json.dumps(
        {k: r[k] for k in ("id", "stage", "messages")}, ensure_ascii=False) for r in rows).encode("utf-8"))).decode()
    code = TEMPLATE
    for k, v in {"__PAYLOAD__": repr(payload), "__SMOKE_N__": str(SMOKE_N), "__HUB__": hub,
                 "__VLLM_KW__": repr(kw), "__SEEDS__": repr(DRAFT_SEEDS), "__DRAFT__": repr(DRAFT_SAMPLING),
                 "__GREEDY__": repr(greedy), "__STAGE__": stage, "__MODEL__": model,
                 "__PHASH__": hashes.pop(), "__VLLM__": VLLM_VERSION}.items():
        code = code.replace(k, v)
    out = JOBS / f"{stage}-{model}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.py").write_text(code, encoding="utf-8")
    slug = f"fcc-{stage}-{model}".replace("_", "-").replace(".", "-")[:50]
    (out / "job.json").write_text(json.dumps({"slug": slug, "title": slug, "datasets": [], "gpu": True,
                                              "internet": True}), encoding="utf-8")
    print(out, len(rows), "requests", "stages", sorted(stages), f"{len(code) / 1e6:.2f} MB")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("requests", type=Path)
    ap.add_argument("--model", choices=sorted(MODELS), default="qwen3-8b")
    ap.add_argument("--max-tokens", type=int, help="greedy output cap (retries of cut-off outputs)")
    a = ap.parse_args(argv)
    build(a.requests, a.model, a.max_tokens)


if __name__ == "__main__":
    main()
