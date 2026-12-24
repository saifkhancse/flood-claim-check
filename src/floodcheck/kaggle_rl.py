"""Kaggle job: train a small open drafter with the map checker as its reward (GRPO + LoRA).

    python -m floodcheck.kaggle_rl --workers base grpo:1      -> outputs/kaggle_jobs/rl-base-grpo1/
    python -m floodcheck.kaggle_rl --workers grpo:2 grpo:3
    python -m floodcheck.kaggle_rl --workers grpo:1:flat       (ablation: flat right/wrong points, no base-rate correction)

Each worker runs on its own T4 (Kaggle gives two). Workers:
  base           the untrained model, same 4-bit load and same generation path as the trained
                 ones; 8 samples per eval prompt (3 for the plain baseline, 8 for best-of-8)
  grpo:SEED[:v]  GRPO with LoRA on the train prompts for a fixed number of steps (no
                 checkpoint picking), then 3 samples per eval prompt

The reward code is the pure-python part of reward.py, copied in. Only the train and dev
councils' place tables travel with the job; test drafts are scored locally, so the sealed
test councils' map facts never reach the training run.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

from . import geo, reward

JOBS = geo.ROOT / "outputs" / "kaggle_jobs"
DATA = geo.ROOT / "outputs" / "rl" / "data"
HUB = "unsloth/Qwen3-4B-Instruct-2507"
MIN_FRAC = 0.20  # graded "at risk" threshold, picked on the dev councils by the rule in docs/c2_plan.md

# Settings frozen before the first run, reward now r3 (docs/c2_plan.md). Smoke runs override only the step count and set sizes.
TRAIN = {
    "max_steps": 150, "learning_rate": 5e-6, "lr_scheduler_type": "constant_with_warmup",
    "warmup_steps": 8, "per_device_train_batch_size": 8, "gradient_accumulation_steps": 4,
    "num_generations": 8, "max_completion_length": 768,
    "temperature": 1.0, "beta": 0.0, "weight_decay": 0.0, "max_grad_norm": 0.2,
    "logging_steps": 1, "save_strategy": "no", "report_to": "none", "optim": "adamw_8bit",
}
LORA = {"r": 32, "lora_alpha": 64, "lora_dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
EVAL_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 900}  # = drafting run
EVAL_SEEDS = (11, 22, 33)
BON_SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)

WORKER = r'''
import json, os, sys, time, random, gzip
t0 = time.time()
MODE, SEED, VARIANT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
RUN = sys.argv[4]
SMOKE = os.environ.get("SMOKE") == "1"
os.makedirs(RUN, exist_ok=True)
log = open(os.path.join(RUN, "worker.log"), "a", buffering=1)
def say(*a):
    print(*a, file=log, flush=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rw
CFG = json.load(open("cfg.json"))
tabs = json.loads(gzip.decompress(open("tables.json.gz", "rb").read()))
nat = frozenset(tabs.pop("__national__"))
CHK = {a: rw.TableChecker(t, nat, CFG.get("min_frac")) for a, t in tabs.items()}
KEYS = {a: c.populated_keys() for a, c in CHK.items()}
R = dict({"main": rw.R3, "flat": rw.R3_FLAT}[VARIANT])
data = {s: [json.loads(l) for l in open(f"{s}.jsonl", encoding="utf-8")] for s in ("train", "dev", "test")}
if SMOKE:
    data = {"train": data["train"][:16], "dev": data["dev"][:2], "test": data["test"][:4]}

import torch
from unsloth import FastLanguageModel
random.seed(SEED); torch.manual_seed(SEED)
model, tok = FastLanguageModel.from_pretrained(
    model_name=CFG["hub"], max_seq_length=2048, load_in_4bit=True, fast_inference=True,
    max_lora_rank=CFG["lora"]["r"], gpu_memory_utilization=0.55, random_state=SEED)
say("loaded", round(time.time() - t0), "s")
model = FastLanguageModel.get_peft_model(model, use_gradient_checkpointing="unsloth",
                                         random_state=SEED, **CFG["lora"])

def render(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

meta = {"mode": MODE, "seed": SEED, "variant": VARIANT, "hub": CFG["hub"], "smoke": SMOKE,
        "reward_cfg": R}
lora = None
if MODE == "grpo":
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    import inspect
    ds = Dataset.from_list([{"prompt": r["messages"], "area": r["area"], "place": r["place"]}
                            for r in data["train"]]).shuffle(seed=SEED)
    parts = open(os.path.join(RUN, "reward_parts.jsonl"), "a", buffering=1)
    from collections import deque
    from transformers import TrainerCallback
    recent = deque(maxlen=320)  # about ten steps of drafts
    class Tripwire(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            why = rw.tripwire(list(recent)) if state.global_step >= 30 else None
            if why:
                meta["stopped_early"] = f"step {state.global_step}: {why}"
                control.should_training_stop = True
            return control
    def map_reward(prompts, completions, area, place, **kw):
        out = []
        for c, a, p in zip(completions, area, place):
            text = c[0]["content"] if isinstance(c, list) else c
            s = rw.score(text, CHK[a], p, R, KEYS[a])
            out.append(s["reward"])
            recent.append({"n_claims": s["n_claims"], "n_checked": s.get("n_checked", 0)})
            parts.write(json.dumps({k: s.get(k) for k in ("reward", "faith", "info", "spec", "undeclared",
                                     "orphan", "n_claims", "bad_lines", "uncheckable", "n_checked", "reason")}) + "\n")
        return out
    t = dict(CFG["train"])
    if SMOKE:
        t["max_steps"] = 3
    fields = set(inspect.signature(GRPOConfig.__init__).parameters)
    dropped = sorted(k for k in t if k not in fields)
    t = {k: v for k, v in t.items() if k in fields}
    meta["grpo_args"], meta["grpo_args_dropped"] = t, dropped
    if dropped:  # a setting that silently vanishes is a different experiment
        raise SystemExit(f"GRPOConfig does not know: {dropped}")
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)  # L4 yes, T4 no
    meta["precision"], meta["gpu"] = ("bf16" if bf16 else "fp16"), torch.cuda.get_device_name(0)
    args = GRPOConfig(output_dir=os.path.join(RUN, "trainer"), seed=SEED, fp16=not bf16, bf16=bf16, **t)
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[map_reward],
                          args=args, train_dataset=ds, callbacks=[Tripwire()])
    t1 = time.time()
    trainer.train()
    meta["train_seconds"] = round(time.time() - t1, 1)
    json.dump(trainer.state.log_history, open(os.path.join(RUN, "log_history.json"), "w"))
    if meta.get("stopped_early"):  # it is gaming the reward again: no evaluation, fail loudly
        json.dump(meta, open(os.path.join(RUN, "run_meta.json"), "w"), indent=1)
        say("stopped", meta["stopped_early"])
        raise SystemExit(meta["stopped_early"])
    model.save_lora(os.path.join(RUN, "adapter"))
    lora = model.load_lora(os.path.join(RUN, "adapter"))
    say("trained", meta["train_seconds"], "s")

from vllm import SamplingParams
seeds = CFG["bon_seeds"] if MODE == "base" else CFG["eval_seeds"]
for split in ("dev", "test"):
    rows = data[split]
    texts, keys, params = [], [], []
    for r in rows:
        x = render(r["messages"])
        for s in seeds:
            texts.append(x); keys.append((r["id"], s))
            params.append(SamplingParams(seed=s, **CFG["eval_sampling"]))
    t1 = time.time()
    outs = model.fast_generate(texts, sampling_params=params, lora_request=lora)
    meta[f"{split}_gen_seconds"] = round(time.time() - t1, 1)
    with open(os.path.join(RUN, f"gens_{split}.jsonl"), "w", encoding="utf-8") as f:
        for (rid, s), o in zip(keys, outs):
            c = o.outputs[0]
            f.write(json.dumps({"id": rid, "sample": s, "text": c.text, "finish_reason": c.finish_reason,
                                "output_tokens": len(c.token_ids)}, ensure_ascii=False) + "\n")
from importlib.metadata import version
meta["versions"] = {p: version(p) for p in ("unsloth", "trl", "vllm", "torch", "transformers", "peft")}
meta["total_seconds"] = round(time.time() - t0, 1)
json.dump(meta, open(os.path.join(RUN, "run_meta.json"), "w"), indent=1)
say("done", meta["total_seconds"], "s")
'''

TEMPLATE = r'''# %% [markdown]
# # flood-claim-check: drafter trained with the flood map checker as reward
# Workers: __WORKERS__ (one per T4). Writes per worker: adapter/, log_history.json,
# reward_parts.jsonl, gens_dev.jsonl, gens_test.jsonl, run_meta.json, worker.log.

# %%
import base64, gzip, json, os, subprocess, sys, time
SMOKE = os.environ.get("SMOKE") == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
WORK = os.path.join(OUT, "rl_job")
os.makedirs(WORK, exist_ok=True)
t0 = time.time()
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unsloth", "vllm"], capture_output=True, text=True)
print("pip rc", r.returncode, "in", round(time.time() - t0), "s", flush=True); print(r.stderr[-3000:], flush=True)

# %%
FILES = __FILES__
for name, blob in FILES.items():
    with open(os.path.join(WORK, name), "wb") as f:
        f.write(gzip.decompress(base64.b64decode(blob)))
print(sorted(os.listdir(WORK)), flush=True)

# %%
import torch
print("gpus", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
WORKERS = __WORKERS__
procs = []
for gpu, w in enumerate(WORKERS):
    parts = w.split(":")
    mode, seed, variant = parts[0], (parts[1] if len(parts) > 1 else "0"), (parts[2] if len(parts) > 2 else "main")
    run = os.path.join(OUT, "runs", w.replace(":", "_"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % max(1, torch.cuda.device_count())))
    lf = open(os.path.join(OUT, f"stdout_{w.replace(':', '_')}.txt"), "w")
    procs.append((w, subprocess.Popen([sys.executable, "worker.py", mode, seed, variant, run],
                                      cwd=WORK, env=env, stdout=lf, stderr=subprocess.STDOUT)))
    time.sleep(90)  # stagger model loads
while any(p.poll() is None for _, p in procs):
    time.sleep(60)
    print(round((time.time() - t0) / 60), "min", [(w, p.poll()) for w, p in procs], flush=True)
for w, p in procs:
    print(w, "exit", p.returncode, flush=True)
    print(open(os.path.join(OUT, f"stdout_{w.replace(':', '_')}.txt"), errors="replace").read()[-4000:], flush=True)
sys.exit(max(abs(p.returncode) for _, p in procs))  # a dead worker must not look like a finished job
'''


def pure_reward_source() -> str:
    src = Path(reward.__file__).read_text(encoding="utf-8")
    start = src.index("# ======================================================================== pure python")
    end = src.index("# ==================================================================== end pure python")
    return "from __future__ import annotations\n" + src[start:end]


def _blob(b: bytes) -> str:
    return base64.b64encode(gzip.compress(b)).decode()


def build(workers: list[str]) -> Path:
    train_dev = [a for a, m in geo.RL_AREAS.items() if m["split"] in ("train", "dev")]
    tabs, nat = reward.load_tables(train_dev)
    tabs = {a: t for a, t in tabs.items()}
    tabs["__national__"] = sorted(nat)
    cfg = {"hub": HUB, "min_frac": MIN_FRAC, "train": TRAIN, "lora": LORA, "eval_sampling": EVAL_SAMPLING,
           "eval_seeds": list(EVAL_SEEDS), "bon_seeds": list(BON_SEEDS)}
    files = {"worker.py": WORKER.encode(), "rw.py": pure_reward_source().encode(),
             "cfg.json": json.dumps(cfg).encode(), "tables.json.gz": gzip.compress(json.dumps(tabs).encode())}
    for s in ("train", "dev", "test"):
        rows = [json.loads(x) for x in (DATA / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
        files[f"{s}.jsonl"] = "\n".join(json.dumps({k: r[k] for k in ("id", "area", "place", "messages")},
                                                   ensure_ascii=False) for r in rows).encode()
    code = TEMPLATE.replace("__FILES__", repr({k: _blob(v) for k, v in files.items()}))
    code = code.replace("__WORKERS__", repr(workers))
    name = "rl-" + "-".join(w.replace(":", "") for w in workers)
    out = JOBS / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.py").write_text(code, encoding="utf-8")
    slug = f"fcc-{name}"[:50]
    (out / "job.json").write_text(json.dumps({"slug": slug, "title": slug, "datasets": [], "gpu": True,
                                              "internet": True}), encoding="utf-8")
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(out, f"{len(code) / 1e6:.2f} MB")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", nargs="+", required=True)
    build(ap.parse_args(argv).workers)


if __name__ == "__main__":
    main()
