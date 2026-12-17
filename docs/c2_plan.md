# C2 plan: the flood map as a training signal

Written 17 Dec 2026, before any training run. Nothing below gets changed after results come in;
if something has to change, it goes in the log at the bottom with a date and a reason.

## Question

The first run showed that drafts only get the flood facts right when the map facts are pasted
into the prompt (C2). Here the map is used one step earlier: as the reward that trains a small
open drafter. Does a 4B model trained against the map checker write plans whose place and flood
claims hold up, with no map facts in the prompt?

## Setup

| what | value |
|---|---|
| model | `unsloth/Qwen3-4B-Instruct-2507` (Apache 2.0), 4-bit, LoRA r32 alpha 64 on all linear layers |
| method | GRPO (TRL GRPOTrainer through Unsloth), 150 steps, lr 5e-6, 8 completions per prompt, beta 0 |
| output format | normal plan text, then a `CLAIMS` block, one line per claim: `place / hazard / scenario / relation` (`prompts/rl/claims_block.txt`) |
| reward | r2 in `src/floodcheck/reward.py`, scored against tables built from the same CFRAM layers and gazetteer as the geometric checker (the tables match it on every Cork and Dublin key, see tests) |
| sampling at eval | same as the drafting run: temperature 0.7, top p 0.8, top k 20, 900 tokens |
| compute | Kaggle 2x T4, one worker per GPU |

## Splits (by council, so no place is shared)

| split | councils | prompts |
|---|---|---|
| train | Galway County, Mayo, Donegal, Sligo, Wexford, Louth, Wicklow, Kilkenny, Westmeath, Offaly (none borders the test councils) | 40 towns each, C0 style |
| dev | Meath, Kildare | settings are only ever looked at here |
| test, sealed | Cork County and Dublin City, the 54 targets of the first run, C0 and C1 | scored once, at the end |
| zero-shot | Limerick, 24 towns, C0 | never seen in training or dev |

The test and Limerick tables never leave this machine: Kaggle only gets train and dev tables,
and the test generations come back as text and are scored locally.

## Reward r2

Per claim, with b the share of covered populated places in that council that the map shows
exposed for that hazard and scenario:

* "at risk": right +2(1-b), wrong -2b. Saying "at risk" everywhere earns exactly zero.
* "not at risk": right +2b, wrong -4(1-b). A false all-clear costs twice a miss.
* Pluvial or groundwater: 0 (not on the maps, so not checkable). Unknown place -1. Place outside
  the council -0.5. Ambiguous name -0.25. Place with no map coverage 0.
* Scores add up over distinct places, at most 4. Plus 0.2 for naming a scenario on true claims;
  minus 0.5 times the share of places named in the text but not declared, and minus 0.5 times
  the share declared but never named; -0.2 over 8 claims; -1 with no block.

Why not r1 (a mean claim score plus a bonus): probes on the test targets, before training, showed
that a policy that knows nothing and writes "<target> at risk" scored +0.51 under r1, above every
real 8B draft, since most towns with map coverage are flood towns (b = 0.90 in Cork). Under r2 the
same policy gets +0.13, four random places "at risk" +0.31, and an oracle naming four true places
+2.64. r1 is kept as an ablation run to show what the naive reward teaches.

## Runs

| run | what it controls for |
|---|---|
| base 4B, 3 samples | same model, same 4-bit load, same generation path, no training |
| base 4B best-of-8, picked by the checker | same checker used at test time instead of training (test-time compute) |
| GRPO r2, seeds 1, 2, 3 | the method; fixed 150 steps, no checkpoint picking |
| GRPO r1, seed 1 | naive reward ablation |
| first run Qwen3-8B and Granite 8B, C0/C1/C2 | reference points: bigger models with and without the map in the prompt |

Planned later control: rejection-sampling fine-tuning on checker-approved drafts.

## Scoring

1. Tag score: r2 and per-claim labels on the sealed test, from the `CLAIMS` block.
2. Text score (guards against a model that learns to write good tags and loose prose): the
   first run's extractor and geometric checker run on the prose only, block removed. Report
   supported, contradicted and unverifiable rates, and how often the tags agree with the prose.
3. Plan usefulness does not drop: actions per plan, places named, length.
4. Stats: 3-seed mean and spread; bootstrap 95% intervals over targets; McNemar on paired
   contradicted-claim rates against base.

## Log

* 17 Dec: r1 replaced by r2 after the trivial-policy probes, before any training run.
